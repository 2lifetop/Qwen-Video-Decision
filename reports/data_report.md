# Synthetic Video-Decision Data Report

- Total samples: 400
- Validation errors: 0
- Unique videos: 400

## Samples per task

| task | total | train | val | test |
|---|---|---|---|---|
| structured_decision | 100 | 80 | 10 | 10 |
| multiple_choice | 100 | 80 | 10 | 10 |
| content_review | 100 | 80 | 10 | 10 |
| recommendation_ranking | 100 | 80 | 10 | 10 |

## Answer label distribution (top 10 per task)

### structured_decision

- `blue/circle/center`: 5
- `red/star/center`: 5
- `red/triangle/center`: 4
- `blue/square/left`: 4
- `green/triangle/center`: 4
- `yellow/circle/left`: 4
- `red/triangle/right`: 4
- `blue/circle/right`: 3
- `green/star/center`: 3
- `red/triangle/left`: 3

### multiple_choice

- `B`: 29
- `C`: 28
- `A`: 24
- `D`: 19

### content_review

- `approve/safe`: 33
- `reject/violence`: 26
- `reject/privacy`: 22
- `reject/spam`: 19

### recommendation_ranking

- `B>D>C>A`: 10
- `C>A>B>D`: 8
- `A>C>D>B`: 7
- `B>C>A>D`: 6
- `B>A>C>D`: 6
- `A>C>B>D`: 5
- `C>B>A>D`: 5
- `B>C>D>A`: 5
- `C>D>B>A`: 5
- `D>A>B>C`: 5

