import unittest
from task1_engine import generate,generate_queries,detect,normalize,entities
class TestTask1(unittest.TestCase):
 def test_detection(self):
  self.assertEqual(detect('When was ISRO established?'),'english')
  self.assertEqual(detect('भारत में पानी की कमी क्यों है?'),'hindi_devanagari')
  self.assertEqual(detect('bharat me pani ki kami kyu hai?'),'roman_hindi')
  self.assertEqual(detect('Green Revolution ka Indian farmers par kya impact hua?'),'mixed')
 def test_normalization(self):self.assertEqual(normalize('  a   b  '),'a b')
 def test_entities(self):self.assertIn('Chandrayaan-3',entities('ISRO Chandrayaan-3'))
 def test_json_contract(self):
  for q in ['When was ISRO established?','bharat me pani ki kami kyu hai?','भारत में जल संरक्षण क्यों जरूरी है?']:
   out=generate(q)
   self.assertTrue(out['ranked_queries']);self.assertEqual(out['ranked_queries'][0]['rank'],1)
   self.assertEqual(out['mode'],'offline');self.assertEqual(out['executed_models'],[])
 def test_callable_interface(self):
  out=generate_queries('When was ISRO established?')
  self.assertEqual(out['language'],'english')
  self.assertEqual(out['search_queries'],out['ranked_queries'])
  self.assertIn('key_terms',out)
 def test_invalid_mode(self):
  with self.assertRaises(ValueError):generate('hello',mode='invalid')
 def test_empty(self):
  with self.assertRaises(ValueError):generate(' ')
if __name__=='__main__':unittest.main()
