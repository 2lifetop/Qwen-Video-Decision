# Synthetic Video-Decision Data Report

- Total samples: 1200
- Validation errors: 0
- Unique videos: 1200

## Samples per task

| task | total | train | val | test |
|---|---|---|---|---|
| structured_decision | 300 | 240 | 30 | 30 |
| multiple_choice | 300 | 240 | 30 | 30 |
| content_review | 300 | 240 | 30 | 30 |
| recommendation_ranking | 300 | 240 | 30 | 30 |

## Answer label distribution (top 10 per task)

### structured_decision

- `blue/square/left`: 12
- `red/circle/left`: 11
- `red/triangle/right`: 11
- `blue/star/right`: 9
- `green/star/center`: 9
- `yellow/circle/left`: 9
- `blue/triangle/left`: 9
- `red/square/right`: 9
- `red/triangle/center`: 8
- `yellow/star/right`: 8

### multiple_choice

- `D`: 79
- `A`: 75
- `B`: 74
- `C`: 72

### content_review

- `approve/safe`: 115
- `reject/privacy`: 67
- `reject/violence`: 60
- `reject/spam`: 58

### recommendation_ranking

- `D>B>A>C`: 22
- `C>D>B>A`: 18
- `D>C>B>A`: 16
- `C>A>B>D`: 16
- `B>A>C>D`: 16
- `B>C>D>A`: 16
- `D>A>B>C`: 16
- `B>C>A>D`: 15
- `A>C>D>B`: 15
- `A>C>B>D`: 15

