# Recognize once or vote across frames?

**CS 543 / Group 2 / ICDAR 2015 Text in Videos**

A learned selector scores every crop of a word and sends one to the TRBA recognizer. Majority voting sends every crop to TRBA and returns the most frequent nonblank reading. These three examples show when that choice matters. Each animation loops and pauses on the result.

## 1. Both methods read the train number correctly

![DBNet finds 47 views of 112.57. The selector picks frame 376 and gets the same reading as voting.](selection.gif)

We used the annotated identity to group 47 DBNet detections. The selector read **112.57** from frame 376. Voting reached the same answer using all 47 crops. The last crop shows only part of the number.

## 2. A higher score leads to an extra digit

![Adjacent crops of 910 yield different readings. The selector picks frame 68, which TRBA reads as 1910.](recognition-error.gif)

Here we used annotated boxes and identities. Frame 68 narrowly outranked frame 67, but TRBA read **1910** on the selected crop. Voting recovered **910** with 60 of 110 votes. The scores estimate feature similarity, not the probability that TRBA will read every character correctly.

## 3. One number splits across 17 predicted IDs

![The annotated identity stays fixed while the overlap tracker assigns 17 IDs across the same 47 matched views.](fragmentation.gif)

Follow the train number from the first example. Each tick represents one matched view. The left side uses the annotated identity. The right side shows the IDs assigned by the overlap tracker to DBNet detections. Across five videos, **3,077 of 3,893 predicted tracks** contained a single crop, leaving the selector no choice.

## What changed across five videos?

DBNet found 175 of 235 readable words. With detections grouped by annotated identity, selection used **90.7% fewer OCR inputs**. Batched voting read eight more words correctly in about the same time.

| Method | OCR inputs | Correct words | Word recall | Recognition time |
|:--|--:|--:|--:|--:|
| Learned selection | 175 | 115 | 48.9% | 6.80 s |
| Batched voting | 1,872 | 123 | 52.3% | 6.55 s |

Recall includes all 235 references. Times are medians of three warmed runs on an NVIDIA RTX 2080 SUPER. The selector scored crops individually. Voting processed up to 64 crops per batch within a track. Timing includes scoring or vote tallying and excludes detection, tracking, video decoding and crop rectification.

Source clips from [ICDAR 2015 Text in Videos](https://rrc.cvc.uab.es/?ch=3&com=downloads) include `video_51_7_4` (train) and `video_54_7_4` (signal). Playback is slowed for inspection.
