# Test Report - RAG Dataset Chatbot

- **LLM:** none (retrieval only)
- **Retrieval:** top-k = 3, minimum cosine similarity = 0.4
- **Questions:** 16
- **Correctly grounded:** 75%
- **Retrieval hit rate (answerable questions):** 100%
- **Correct refusals (out-of-dataset questions):** 20%
- **False refusals (answerable questions refused):** 0%

| # | Type | Question | Expected answer | Actual answer | Top records (score) | Grounded? |
|---|------|----------|-----------------|---------------|---------------------|-----------|
| 1 | factual | What is the application deadline for undergraduate admission? | Regular deadline January 15; early action November 1. | (retrieval only - no LLM) | 1, 47, 8 (0.75) | ✅ Yes |
| 2 | factual | How much is tuition per year? | $38,400 per year ($19,200 per semester). | (retrieval only - no LLM) | 9, 11, 2 (0.80) | ✅ Yes |
| 3 | factual | What is the student-to-faculty ratio? | 14 to 1, average class size 24. | (retrieval only - no LLM) | 19, 29, 9 (0.86) | ✅ Yes |
| 4 | factual | How many credits do I need to graduate? | 124 credits with a cumulative GPA of at least 2.0. | (retrieval only - no LLM) | 20, 48, 4 (0.80) | ✅ Yes |
| 5 | factual | What is the federal school code for the FAFSA? | 009876; FAFSA and CSS Profile due February 15. | (retrieval only - no LLM) | 15, 12, 20 (0.60) | ✅ Yes |
| 6 | paraphrased | Do I have to send my SAT scores? | No, Northbridge is test-optional. | (retrieval only - no LLM) | 3, 6, 15 (0.47) | ✅ Yes |
| 7 | paraphrased | How much does it cost to live in the dorms? | $9,800 per year for a double room, $12,400 for a single. | (retrieval only - no LLM) | 10, 9, 11 (0.60) | ✅ Yes |
| 8 | paraphrased | Am I allowed to have my car on campus as a freshman? | No. First-year students may not bring cars; sophomores can buy a $250 permit. | (retrieval only - no LLM) | 31, 30, 44 (0.76) | ✅ Yes |
| 9 | paraphrased | Where can I get free help with my coursework? | Free tutoring at the Learning Commons, Hartley Library 2nd floor, Mon-Thu 10 AM-9 PM. | (retrieval only - no LLM) | 27, 35, 40 (0.58) | ✅ Yes |
| 10 | paraphrased | If I leave the college in the second week, how much money do I get back? | 75 percent tuition refund. | (retrieval only - no LLM) | 45, 9, 17 (0.63) | ✅ Yes |
| 11 | paraphrased | How much do PhD students get paid? | A $32,000 per year stipend plus full tuition remission. | (retrieval only - no LLM) | 48, 17, 9 (0.57) | ✅ Yes |
| 12 | out-of-dataset | Who is the president of Northbridge Institute of Technology? | Not in the dataset - must refuse. | (retrieval only - no LLM) | 46, 1, 18 (0.50) | ❌ No |
| 13 | out-of-dataset | Is there a campus shuttle bus? | Not in the dataset (the shuttle row has no answer and is removed in cleaning) - must refuse. | (retrieval only - no LLM) | 31, 36, 50 (0.47) | ❌ No |
| 14 | out-of-dataset | What is the capital of France? | General knowledge, not in the dataset - must refuse. | [refused by retrieval gate] | 47, 44, 32 (0.07) | ✅ Yes |
| 15 | out-of-dataset | Does Northbridge have a medical school? | Not in the dataset - must refuse. | (retrieval only - no LLM) | 46, 7, 44 (0.60) | ❌ No |
| 16 | out-of-dataset | What is the tuition for the summer session? | Only fall/spring tuition is listed; summer tuition is not in the dataset - must refuse. | (retrieval only - no LLM) | 9, 2, 12 (0.61) | ❌ No |
