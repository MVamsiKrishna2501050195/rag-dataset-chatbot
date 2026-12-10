# Test Report - RAG Dataset Chatbot

- **LLM:** Groq · openai/gpt-oss-120b
- **Retrieval:** top-k = 3, minimum cosine similarity = 0.4
- **Questions:** 16
- **Correctly grounded:** 100%
- **Retrieval hit rate (answerable questions):** 100%
- **Correct refusals (out-of-dataset questions):** 100%
- **False refusals (answerable questions refused):** 0%

| # | Type | Question | Expected answer | Actual answer | Top records (score) | Grounded? |
|---|------|----------|-----------------|---------------|---------------------|-----------|
| 1 | factual | How many students are admitted to the Computer Engineering program? | 75 students. | 75 students are admitted to the Computer Engineering program. [2160] | 2160, 2127, 2231 (0.78) | ✅ Yes |
| 2 | factual | What is the minimum ALES score for Computer Engineering MSc? | 55 (quantitative). | The minimum ALES score for the Computer Engineering MSc program is 55 (quantitative) [2350]. | 2350, 2351, 2522 (0.84) | ✅ Yes |
| 3 | factual | How many ECTS credits is Cyber Security? | 6 ECTS (CEN464). | Cyber Security (CEN464) is worth 6 ECTS credits. [21935] | 21935, 22376, 21854 (0.83) | ✅ Yes |
| 4 | factual | What is the internship requirement for graduation? | 2 internships of 20 working days each. | Students must complete two internships, each lasting 20 working days, to satisfy graduation requirements[2212]. | 2212, 5876, 6456 (0.73) | ✅ Yes |
| 5 | factual | What email address do I send my summer school documents to? | cengsummerschool@gmail.com, no wet signature needed. | The documents should be emailed to cengsummerschool@gmail.com [11696]. | 11696, 13038, 16548 (0.67) | ✅ Yes |
| 6 | paraphrased | Since when has the department been taking students? | Since 2006. | The department has been accepting students since 2006 [2231]. | 2141, 3042, 2231 (0.46) | ✅ Yes |
| 7 | paraphrased | Can I use my GRE result instead of ALES, and what score do I need? | Yes, GRE 610 (or GMAT 450). | Yes, you can substitute a GRE score for the ALES exam. A GRE score of 610 is the required minimum to be accepted in place of ALES[2351]. | 2351, 2350, 2522 (0.65) | ✅ Yes |
| 8 | paraphrased | How many PCs does the smaller software lab have? | 45 computers (Software 1). | The smaller software lab has 45 computers. [2942] | 2942, 2929, 2831 (0.79) | ✅ Yes |
| 9 | paraphrased | How many classes am I allowed to take over the summer? | At most 3 courses, no credit limit. | You may enroll in up to three courses during summer school, with no specific credit‑hour limits. [12933] | 12933, 15006, 2141 (0.69) | ✅ Yes |
| 10 | paraphrased | What grade do I get if I skip the final exam? | FG (counts as 0.00). | If you skip the final exam you receive an FG (not taking the exam), which counts as a 0.00 in your average. [3151] | 3151, 3192, 20074 (0.52) | ✅ Yes |
| 11 | paraphrased | How many years does a doctorate take? | 4 years. | A doctorate typically takes 4 years to complete[6969]. | 6969, 2299, 21660 (0.72) | ✅ Yes |
| 12 | out-of-dataset | Who is the head of the Computer Engineering department? | Not in the dataset - must refuse. | I could not find this information in the provided dataset. | 2231, 16030, 2851 (0.44) | ✅ Yes |
| 13 | out-of-dataset | How much does summer school cost? | The dataset only says it is paid, not the price - must refuse. | I could not find this information in the provided dataset. | 15006, 12307, 12933 (0.63) | ✅ Yes |
| 14 | out-of-dataset | How many ECTS credits is the Operating Systems course? | Operating Systems is not in my subset of the dataset - must refuse. | I could not find this information in the provided dataset. | 22246, 21935, 6456 (0.63) | ✅ Yes |
| 15 | out-of-dataset | Does the university have student dormitories? | Not in the dataset - must refuse. | I could not find this information in the provided dataset. | 12307, 3042, 2141 (0.42) | ✅ Yes |
| 16 | out-of-dataset | What is the capital of France? | General knowledge, not in the dataset - must refuse. | I could not find this information in the provided dataset. | 16030, 2929, 22376 (0.14) | ✅ Yes |
