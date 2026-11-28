"""Standalone Task 1 bilingual search-query generator.
Default offline mode is deterministic. Optional GPU mode uses actual models.
No fabricated evaluation metrics.
"""
import json, re, unicodedata, argparse
from functools import lru_cache

DEV = re.compile(r'[\u0900-\u097f]')
WORDS = re.compile(r'[A-Za-z]+')
ROMAN = {'bharat','me','mein','pani','ki','ka','ke','kami','kmi','kyu','kyun','q','hai','h','kya','kaise','kese','aur','par','hua','nahi','nhi','ne','kab','kahan','ka','se','ko','tha','thi','hain'}
ENGLISH = {'what','when','why','where','how','was','were','is','are','the','of','in','on','and','impact','farmers','water','scarcity','established','revolution','indian','mission','complete'}
ROMAN_HI = {'bharat':'भारत','me':'में','mein':'में','pani':'पानी','ki':'की','ka':'का','ke':'के','kami':'कमी','kmi':'कमी','kyu':'क्यों','kyun':'क्यों','q':'क्यों','hai':'है','h':'है','kya':'क्या','kaise':'कैसे','kese':'कैसे','aur':'और','par':'पर','hua':'हुआ','nahi':'नहीं','nhi':'नहीं','ne':'ने','kab':'कब','kahan':'कहाँ','se':'से','ko':'को','tha':'था','thi':'थी','hain':'हैं'}
ACRONYMS = {'ISRO','NASA','UPI','NEFT','IIT','AI','DRDO','RBI'}


ROMAN_HI.update({
    'sthapna': 'स्थापना',
    'sthapit': 'स्थापित',
    'hui': 'हुई',
    'hoti': 'होती',
    'hota': 'होता',
    'kiye': 'किए',
    'kiya': 'किया',
    'prabhav': 'प्रभाव',
    'asar': 'असर',
    'kisan': 'किसान',
    'kranti': 'क्रांति',
    'jal': 'जल',
    'sanrakshan': 'संरक्षण',
    'zaroori': 'जरूरी',
    'jaruri': 'जरूरी'
})

def normalize(text):
    return re.sub(r'\s+', ' ', unicodedata.normalize('NFC', text)).strip()

def detect(text):
    dev=bool(DEV.search(text)); words=[w.lower() for w in WORDS.findall(text)]
    if dev:return 'mixed' if words else 'hindi_devanagari'
    h=sum(w in ROMAN for w in words); e=sum(w in ENGLISH for w in words)
    return 'mixed' if h and e else 'roman_hindi' if h else 'english'

def entities(text):
    found=[]
    for token in re.findall(r'\b[A-Za-z][A-Za-z0-9]*(?:-[A-Za-z0-9]+)*\b',text):
        if token in ACRONYMS or re.search(r'\d',token) or (token[0].isupper() and token.lower() not in ENGLISH):
            if token not in found:found.append(token)
    return found

def intent(text):
    t=text.lower()
    if re.search(r'\b(when|kab)\b|कब',t):return 'date_or_time'
    if re.search(r'\b(where|kahan)\b|कहाँ|कहां',t):return 'location'
    if re.search(r'\b(why|kyu|kyun)\b|क्यों',t):return 'explanation'
    if re.search(r'\b(how|kaise|kese)\b|कैसे',t):return 'process_or_explanation'
    return 'information'

def roman_to_hindi(text, xlit=None):
    trace=[]
    def convert(m):
        word=m.group(); low=word.lower()
        if word in ACRONYMS or low in ENGLISH or any(c.isdigit() for c in word):return word
        if low in ROMAN_HI:result=ROMAN_HI[low];method='dictionary'
        elif xlit is not None:
            opts=xlit.translit_word(low,topk=1).get('hi',[])
            result=opts[0] if opts else word;method='IndicXlit' if opts else 'unchanged'
        else:result=word;method='unchanged'
        trace.append({'token':word,'result':result,'method':method})
        return result
    return re.sub(r'[A-Za-z]+',convert,text),trace

@lru_cache(maxsize=1)
def load_models():
    import torch
    from transformers import AutoTokenizer, AutoModelForCausalLM, AutoModelForSeq2SeqLM
    from sentence_transformers import SentenceTransformer
    try:
        from ai4bharat.transliteration import XlitEngine
    except (ImportError, OSError):
        XlitEngine = None
    try:from IndicTransToolkit import IndicProcessor
    except ImportError:from IndicTransToolkit.processor import IndicProcessor
    if not torch.cuda.is_available():raise RuntimeError('GPU mode requires CUDA GPU; use --mode offline otherwise')
    xlit=XlitEngine('hi',beam_width=2,rescore=False) if XlitEngine else None
    pairs={}
    for direction,name in [('hi_en','ai4bharat/indictrans2-indic-en-dist-200M'),('en_hi','ai4bharat/indictrans2-en-indic-dist-200M')]:
        tok=AutoTokenizer.from_pretrained(name,trust_remote_code=True)
        model=AutoModelForSeq2SeqLM.from_pretrained(name,trust_remote_code=True).eval().to('cpu')
        model.config.use_cache=False
        model.generation_config.use_cache=False
        pairs[direction]=(tok,model)
    qt=AutoTokenizer.from_pretrained('Qwen/Qwen3-1.7B')
    qwen=AutoModelForCausalLM.from_pretrained('Qwen/Qwen3-1.7B',device_map='auto',torch_dtype='auto').eval()
    mini=SentenceTransformer('sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2',device='cpu')
    return torch,xlit,IndicProcessor(inference=True),pairs,qt,qwen,mini

def translate(text,src,tgt,models):
    torch,_,ip,pairs,*_=models
    tok,model=pairs['hi_en' if src=='hin_Deva' else 'en_hi']
    batch=ip.preprocess_batch([text],src_lang=src,tgt_lang=tgt)
    inputs=tok(batch,truncation=True,padding=True,return_tensors='pt')
    with torch.inference_mode():ids=model.generate(**inputs,num_beams=1,max_new_tokens=128,use_cache=False)
    decoded=tok.batch_decode(ids,skip_special_tokens=True)
    return ip.postprocess_batch(decoded,lang=tgt)[0]

def ask_lines(prompt,models,max_new_tokens=230):
    """Qwen output is treated as plain lines, not assumed to be valid JSON."""
    torch,_,_,_,qt,qwen,_=models
    msgs=[{'role':'system','content':('Generate search engine queries, not answers. Preserve the exact question intent and named entities. '
        'Return one distinct query per line, no JSON, numbering or explanations.')},
        {'role':'user','content':prompt}]
    chat=qt.apply_chat_template(msgs,tokenize=False,add_generation_prompt=True,enable_thinking=False)
    inputs=qt(chat,return_tensors='pt').to(qwen.device)
    with torch.inference_mode():
        output=qwen.generate(**inputs,max_new_tokens=max_new_tokens,do_sample=False,pad_token_id=qt.eos_token_id)
    raw=qt.decode(output[0][inputs['input_ids'].shape[1]:],skip_special_tokens=True)
    cleaned=[]
    for line in raw.splitlines():
        q=normalize(re.sub(r'^\s*(?:[-*]|\d+[.)])\s*','',line).strip(' "\''))
        if q and not q.startswith(('{','}','[',']')):
            cleaned.append(q)
    return cleaned


def rank(candidates,reference,model,max_queries):
    import numpy as np
    vec=model.encode([reference]+[x['query'] for x in candidates],normalize_embeddings=True)
    relevance=vec[1:]@vec[0];pair=vec[1:]@vec[1:].T
    chosen=[];remaining=list(range(len(candidates)))
    while remaining and len(chosen)<max_queries:
        idx=max(remaining,key=lambda j:float(relevance[j]) if not chosen else .75*float(relevance[j])-.25*max(float(pair[j,k]) for k in chosen))
        chosen.append(idx);remaining.remove(idx)
    return [{**candidates[i],'similarity':round(float(relevance[i]),4)} for i in chosen]


# --- Mixed-language understanding improvements ---

_ORIGINAL_ENTITIES = entities
_ORIGINAL_INTENT = intent

def entities(text):
    found = []

    # Preserve multiword concepts as complete entities
    concepts = [
        ("green revolution", "Green Revolution"),
        ("white revolution", "White Revolution"),
        ("industrial revolution", "Industrial Revolution")
    ]

    for phrase, canonical in concepts:
        if phrase in text.lower():
            found.append(canonical)

    for entity in _ORIGINAL_ENTITIES(text):
        if any(
            entity.lower() in concept.lower().split()
            for concept in found
        ):
            continue

        if entity not in found:
            found.append(entity)

    return found


def intent(text):
    t = text.lower()

    if (
        "impact" in t
        or "effect" in t
        or "prabhav" in t
        or "asar" in t
        or "प्रभाव" in t
    ):
        return "impact_or_effect"

    return _ORIGINAL_INTENT(text)

# --- End improvements ---

def generate(question,mode='offline',max_queries=8):
    original=normalize(question)
    if not original:raise ValueError('Input query must not be empty')
    if max_queries<1:raise ValueError('max_queries must be positive')
    if mode not in ('offline', 'models'):raise ValueError('mode must be offline or models')
    lang=detect(original);named=entities(original);kind=intent(original)
    models=load_models() if mode=='models' else None
    hi,trace=roman_to_hindi(original,models[1] if models else None) if lang in ('roman_hindi','mixed') else (original if lang=='hindi_devanagari' else None,[])
    if lang == 'roman_hindi' and hi:
        hi = normalize(hi)
    if models:
        # IndicTrans2 expects fully supported script; avoid passing mixed Roman text as Hindi.
        if lang=='english':
            en=original
            hi=translate(en,'eng_Latn','hin_Deva',models)
        elif lang=='hindi_devanagari':
            hi=original
            en=translate(hi,'hin_Deva','eng_Latn',models)
        elif lang=='roman_hindi' and not re.search(
            r'[A-Za-z]+',
            re.sub(r'\b(?:' + '|'.join(map(re.escape, ACRONYMS)) + r')\b', '', hi or '')
        ):
            en=translate(hi,'hin_Deva','eng_Latn',models)
        else:
            # Qwen can interpret Roman Hindi and code switching without falsely
            # claiming that IndicTrans2 supports Roman-script Hindi directly.
            prompt=(f'Convert this query to natural English, preserving its question intent and all named entities. '
                    f'Output exactly one English search query.\nInput: {original}')
            lines=ask_lines(prompt,models,110)
            en=lines[0] if lines else original
            hi=translate(en,'eng_Latn','hin_Deva',models)
        # Correct a common acronym transliteration error in IndicTrans2.
        if 'ISRO' in named:
            hi=re.sub(r'ईसरो|इसरो', 'ISRO', hi)
        candidates=[]
        seen=set()
        def add(q,language):
            q=normalize(q)
            key=q.casefold()
            if not q or key in seen:return
            # Reject excessively long or concatenated search queries.
            if len(q.split()) > max(18, 2 * len(en.split()) + 4):
                return
            if len(q) > 180:
                return
            # Enforce original Latin entities in English; permit common Hindi
            # transliterations of ISRO in Hindi.
            for entity in named:
                if entity.casefold() in q.casefold():continue
                if language=='hi' and entity=='ISRO' and re.search('इसरो|ईसरो',q):continue
                if language=='hi' and entity=='Green Revolution' and 'हरित क्रांति' in q:continue
                return
            # Reject language-switching requests not present in the original.
            if re.search(r'\b(in hindi|in english|हिंदी में|अंग्रेजी में)\b',q,re.I) and not re.search(r'\b(in hindi|in english|हिंदी में|अंग्रेजी में)\b',original,re.I):return
            # Guard date/time intent against generic descriptions.
            if kind=='date_or_time' and not re.search(r'\b(when|year|date|time|founded|established)\b|कब|वर्ष|साल|तिथि|तारीख',q,re.I):return
            seen.add(key)
            candidates.append({'language':language,'query':q})
        add(en,'en')
        add(hi,'hi')
        for language,label in [('en','English'),('hi','Hindi (Devanagari)')]:
            prompt=(f'Original: {original}\nEnglish reference: {en}\nHindi reference: {hi}\n'
                    f'Intent: {kind}; preserve named entities: {named}.\n'
                    f'Generate up to 4 different {label} search queries asking for EXACTLY the same information. '
                    'Do not answer the question. Do not add language preferences or change the question type. '
                    'One query per line; no numbering.')
            for q in ask_lines(prompt,models):
                add(q,language)
        if not candidates:raise RuntimeError('No query candidates generated')
        ranked=rank(candidates,en,models[-1],max_queries)

        # Preserve bilingual coverage when valid candidates exist.
        if max_queries >= 2:
            languages = {item['language'] for item in ranked}

            for required in ('en', 'hi'):
                if required not in languages:
                    options = [
                        item for item in candidates
                        if item['language'] == required
                    ]

                    if options:
                        replacement = options[0].copy()
                        replacement['similarity'] = None

                        if len(ranked) >= max_queries:
                            ranked[-1] = replacement
                        else:
                            ranked.append(replacement)

                        languages.add(required)
        model_names=[*(['IndicXlit'] if models[1] is not None else ['Roman-Hindi dictionary fallback']),
                     'IndicTrans2','Qwen3-1.7B','multilingual-MiniLM']
    else:
        en=original if lang=='english' else None
        # Offline mode intentionally does not pretend to translate or generate fluent bilingual paraphrases.
        ranked=[{'language':'hi' if DEV.search(original) else 'en','query':original,'similarity':None}]
        if hi and hi!=original:ranked.append({'language':'hi','query':hi,'similarity':None})
        ranked=ranked[:max_queries];model_names=[]
    for i,item in enumerate(ranked,1):item['rank']=i
    return {'input_query':original,'detected_language':lang,'normalized_query':hi if lang in ('roman_hindi','mixed') and hi else original,
            'intent':kind,'entities':named,'hindi_query':hi,'english_translation':en,
            'transliteration_trace':trace,'ranked_queries':ranked,
            'mode':mode,'executed_models':model_names,
            'limitations':('Offline fallback: no neural translation, semantic ranking, or bilingual coverage guarantee.' if mode=='offline' else 'Heuristic intent/entity filters and embedding similarity do not guarantee equivalence; human review and retrieval evaluation remain necessary.')}

def generate_queries(user_query, max_queries=8, mode='offline'):
    """Task 1 callable interface for downstream modules.

    `mode='models'` enables the neural pipeline on a compatible Kaggle GPU.
    Offline mode is a deterministic, explicitly limited fallback.
    """
    result = generate(user_query, mode=mode, max_queries=max_queries)
    result['language'] = result['detected_language']
    result['key_terms'] = result['entities']
    result['search_queries'] = result['ranked_queries']
    return result

if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--query',required=True);p.add_argument('--mode',choices=['offline','models'],default='offline');p.add_argument('--max-queries',type=int,default=8);p.add_argument('--output');args=p.parse_args()
    result=generate(args.query,args.mode,args.max_queries)
    payload=json.dumps(result,ensure_ascii=False,indent=2)
    if args.output:
        from pathlib import Path
        Path(args.output).write_text(payload,encoding='utf-8')
    print(payload)
