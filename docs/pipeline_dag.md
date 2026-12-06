# ai4i\-pdm\-training\-pipeline

Static pipeline structure; loops are not unrolled.

## Pipeline

```mermaid
flowchart TD
  n0["evaluate#45;and#45;gate#45;op"]
  n1["train#45;model#45;op"]
  n2["validate#45;data#45;op"]
  n1 --> n0
  n2 --> n1
```
