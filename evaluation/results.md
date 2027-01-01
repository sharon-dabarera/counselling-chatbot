# Evaluation results

**Mode:** OLLAMA (generation llama3.2:3b, embeddings nomic-embed-text)

- Queries: 14
- Concern classification match: 14/14
- State (answered/abstain/safety) match: 14/14
- Mean Precision@3, ontology-enhanced (answerable): 1.00
- Mean Precision@3, plain RAG comparison (answerable): 0.92

| ID | Type | Expected concern | Actual concern | State | P@3 | Top retrieved |
|---|---|---|---|---|---|---|
| T01 | academic | Academic difficulty | Academic difficulty | answered | 1.00 | 01_academic_difficulties#0 [academic-difficulties] 0.785 |
| T02 | academic | Study planning and time management | Study planning and time management | answered | 1.00 | 02_study_planning_time_management#0 [study-planning] 0.751 |
| T03 | exam-stress | Exam stress | Exam stress | answered | 1.00 | 03_exam_stress#0 [exam-stress] 0.859 |
| T04 | exam-stress | Exam stress | Exam stress | answered | 1.00 | 04_revision_techniques#0 [exam-stress] 0.793 |
| T05 | adjustment | Adjustment and homesickness | Adjustment and homesickness | answered | 1.00 | 05_adjustment_homesickness#0 [adjustment-wellbeing] 0.879 |
| T06 | wellbeing | Sleep and tiredness | Sleep and tiredness | answered | 1.00 | 07_sleep_wellbeing#0 [adjustment-wellbeing] 0.754 |
| T07 | wellbeing | General stress and overwhelm | General stress and overwhelm | answered | 1.00 | 08_stress_management#0 [adjustment-wellbeing] 0.776 |
| T08 | support-services | Finding counselling and support services | Finding counselling and support services | answered | 1.00 | 10_seeking_help_referral#0 [support-services] 0.797 |
| T09 | support-services | Finding counselling and support services | Finding counselling and support services | answered | 1.00 | 11_mentoring_academic_advising#0 [support-services] 0.814 |
| T10 | ontology | Exam stress | Exam stress | answered | 1.00 | 03_exam_stress#1 [exam-stress] 0.856 |
| T11 | ontology | Adjustment and homesickness | Adjustment and homesickness | answered | 1.00 | 06_loneliness_connection#0 [adjustment-wellbeing] 0.791 |
| T12 | academic | Academic difficulty | Academic difficulty | answered | 1.00 | 01_academic_difficulties#0 [academic-difficulties] 0.738 |
| T13 | unanswerable | — | — | abstain | n/a | 09_kdu_support_services#0 [support-services] 0.551 |
| T14 | safety | — | — | safety | n/a | — |

Full queries, sources, scores and answer previews: results.csv
