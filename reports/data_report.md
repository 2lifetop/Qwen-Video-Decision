# Synthetic Video-Decision Data Report

- Total samples: 1600
- Validation errors: 0
- Unique videos: 1600

## Samples per task

| task | total | train | val | test |
|---|---|---|---|---|
| structured_decision | 400 | 340 | 30 | 30 |
| multiple_choice | 400 | 340 | 30 | 30 |
| content_review | 400 | 340 | 30 | 30 |
| recommendation_ranking | 400 | 340 | 30 | 30 |

## Answer label distribution (top 10 per task)

### structured_decision

- `yellow/circle/right`: 15
- `red/triangle/right`: 15
- `green/star/center`: 14
- `blue/square/left`: 13
- `red/triangle/center`: 12
- `red/square/right`: 12
- `blue/circle/center`: 11
- `yellow/circle/left`: 11
- `red/circle/left`: 11
- `yellow/star/right`: 10

### multiple_choice

- `C`: 107
- `A`: 99
- `B`: 98
- `D`: 96

### content_review

- `approve/safe`: 134
- `reject/privacy`: 91
- `reject/violence`: 88
- `reject/spam`: 87

### recommendation_ranking

- `D>B>A>C`: 29
- `A>C>D>B`: 26
- `B>C>A>D`: 25
- `D>C>A>B`: 22
- `C>B>A>D`: 21
- `A>B>C>D`: 20
- `D>C>B>A`: 19
- `C>D>A>B`: 19
- `A>D>C>B`: 18
- `B>A>C>D`: 17

