---
title: "[AICC] 빨리 맞받아치기 vs 생각하고 답하기 - RightNow Duplex와 Haru-4B로 보는 오픈 full-duplex 음성 에이전트"
categories:
  - AI Contact Center
tags:
  - Full-Duplex
  - Speech Reasoning
  - Voice Agent
  - Turn-Taking
---

### 1초 만에 첫마디를 꺼내고 생각한 뒤에 답하는 RightNow Duplex를, 133 ms마다 맞받아치는 Haru-4B와 나란히 놓고 비교해 봅니다.

> 다루는 자료  
> **RightNow Duplex v0** (RightNowAI/duplex-v0): open-source, full-duplex speech reasoning  
> RightNow AI, Hugging Face 모델 카드 + RESULTS.md + 서빙 코드, 2026.11 (preview)  
> 기반 모델: **Step-Audio R1.1** (stepfun-ai/Step-Audio-R1.1), StepFun  

<center><img src="/assets/materials/LLM/duplex_compare/dc_01.png" align="center" alt="RightNow Duplex의 턴 처리 순서: 240 ms 침묵, 끝났는지 묻는 yes/no 판단, 소리 없이 시작한 답변, 1.2 s 뒤 lead-in, 그리고 답" width="680"/></center>
<font size="2"><center> 출처: RightNowAI/duplex-v0 모델 카드 (https://huggingface.co/RightNowAI/duplex-v0), images/how-it-works.png </center>  </font>

<br/>

>  **1. RightNow Duplex는 새로 학습한 음성 모델이 아니라, 33.5B 규모의 speech reasoning 모델 Step-Audio R1.1을 그대로 두고 그 앞에 붙인 full-duplex 서빙 레이어임. 240 ms 침묵이 오면 음성 모델 자신에게 "끝났나요?"를 yes/no 한 토큰으로 묻고, 답변은 소리 없이 미리 시작해 두었다가 허락이 나면 들려줌**
>
>  **2. 답하기 전에 텍스트로 먼저 추론하고, 그 사이 1.2 s 침묵이 이어지면 "확인해 보겠습니다" 류의 lead-in 한 문장을 말함. Big Bench Audio 100문항에서 첫 소리 중앙값 1.0 s, 정답 96/100(텍스트 기준)이지만 답 자체는 중앙값 9.2 s 뒤에 나옴. 듣는 동안 추론하는 방식은 시도했다가 정확도가 떨어져서 꺼 둠**
>
>  **3. Haru-4B가 "프레임 단위로 바로 맞받아치는" 쪽이라면 Duplex는 "생각하고 답하는" 쪽임. 둘 다 Apache-2.0이지만 Duplex는 영어만, 합성 화자로만 측정한 preview이고 이 지연에서 GPU 1장당 통화 1개라서, 상담 콜봇에서는 단순 조회보다 추론이 필요한 일부 구간에 붙이는 형태가 현실적임**

<br/>

----

**본 포스트는 RightNow Duplex v0의 Hugging Face 모델 카드, RESULTS.md, 서빙 코드와 Step-Audio R1.1 모델 카드, 관련 논문을 읽고 정리한 노트입니다.**
원문은 여기에서 보실 수 있습니다. [model card](https://huggingface.co/RightNowAI/duplex-v0), [RESULTS.md](https://huggingface.co/RightNowAI/duplex-v0/blob/main/RESULTS.md), [Step-Audio R1.1](https://huggingface.co/stepfun-ai/Step-Audio-R1.1)

----
#### Contents

1. [Intro - 이번엔 "생각하는" 쪽입니다](#intro)
2. [Duplex는 모델이 아니라 레이어다](#what)
3. [한 턴에서 일어나는 일: 듣기, 판단, 추론, 말하기](#turn)
4. [숫자로 보기: 1.0 s와 9.2 s 사이](#results)
5. [Haru-4B와 나란히 놓기](#compare)
6. [직접 돌려볼 수 있을까?](#local)
7. [AICC 관점: 어떤 상담에 어떤 설계가 맞을까](#aicc)
8. [위험 요소와 한계](#limits)
9. [마치며](#conclusion)
<br />

<a id="intro"></a>
## 1. Intro - 이번엔 "생각하는" 쪽입니다

지난 [Haru-4B](https://myeonghak.github.io/ai%20contact%20center/AICC-Haru-4B/) 글에서는 133 ms 프레임마다 듣고 말하는 네이티브 full-duplex 모델을 살펴봤습니다. 반응은 빠르지만, 4B 베이스 모델이라 지시를 따르거나 복잡한 판단을 하는 쪽은 기대하기 어렵다는 게 결론이었는데요.

그로부터 열흘쯤 지난 11월 30일, RightNow AI라는 팀이 Hugging Face에 **RightNow Duplex v0** 를 올렸습니다. 모델 카드의 첫 줄이 꽤 선명합니다. "말하는 동안 듣고, 답하기 전에 생각하고, 말이 끝나고 1초 뒤에 첫마디가 나온다." 하나의 실시간 오디오 연결에 push-to-talk 없이, 말이 끝난 걸 알아채고, 끼어들기를 허용하고, 자기 GPU에서 돌린다는 설명이 이어집니다.

Haru가 "빨리 맞받아치는" 설계라면 Duplex는 정반대로 "생각하고 답하는" 설계입니다. 상담 콜봇 입장에서는 둘 다 필요한 능력이라, 이번 글에서는 Duplex의 구조와 측정값을 공개 자료 기준으로 꼼꼼히 확인한 뒤 Haru와 나란히 놓고 비교해 보겠습니다. Full-duplex 개념이나 Haru의 내부 구조는 이전 글에서 다뤘으니 여기서는 반복하지 않겠습니다.

참고로 논문이나 별도 블로그는 없고, 아래 숫자는 모두 모델 카드(README), RESULTS.md, config.json, 서빙 코드, 그리고 StepFun의 모델 카드와 논문에서 확인한 값입니다.


<a id="what"></a>
## 2. Duplex는 모델이 아니라 레이어다

저장소를 열어 보면 가장 먼저 눈에 띄는 건 **큰 가중치 파일이 없다** 는 점입니다. Hugging Face API로 파일 목록을 보면 서빙 코드, 평가 스크립트, 그리고 작은 체크포인트 두 개가 전부입니다.

### 바탕: Step-Audio R1.1

실제로 듣고 생각하고 말하는 건 StepFun의 **Step-Audio R1.1** 입니다. Duplex는 이 모델을 "수정 없이" 쓰고 저장소에 포함하지도 않는다고 NOTICE에 적어 두었습니다.

- Hugging Face 메타데이터 기준 파라미터 약 **33.5B (BF16)**, Duplex RESULTS.md 기준 가중치 **62.4 GiB**
- 라이선스 Apache-2.0, StepFun이 배포한 전용 vLLM Docker 이미지로 서빙
- 전신인 Step-Audio-R1 기술 보고서([arXiv 2511.15848](https://arxiv.org/abs/2511.15848))에 따르면 구조는 Qwen2 오디오 인코더(25 Hz, 학습 중 고정) + 어댑터(12.5 Hz로 축소) + Qwen2.5 32B 기반 LLM 디코더이고, 추론 내용을 먼저 생성한 뒤 답을 내는 방식임
- R1.1 모델 카드는 transcript가 아닌 음향 표현에 직접 근거해서 추론한다는 점(acoustic-grounded reasoning)과, Realtime 변형에서 추론 담당 "Formulation Brain"과 발화 담당 "Articulation Brain"을 나눈 Mind-Paced Speaking([arXiv 2510.09592](https://arxiv.org/abs/2510.09592)) 구조를 강조함

즉 Step-Audio R1.1은 **음성을 듣고 추론까지 하는 강한 모델이지만, 기본적으로 "완성된 녹음 하나"를 받아 답하는 턴 단위 모델** 입니다. Duplex 모델 카드의 표현을 빌리면, 대화를 하려면 그 이상이 필요하다는 거죠. 언제 말이 끝났는지 알아야 하고, 끼어들기를 받아야 하고, 생각하는 동안 상대를 침묵 속에 두면 안 된다는 것. RightNow가 만든 건 바로 그 부분입니다.

### Duplex가 직접 만든 것

<center><img src="/assets/materials/LLM/duplex_compare/dc_02.png" align="center" alt="RightNow Duplex 구성도: 고객 오디오가 WebSocket endpoint로 들어오고, endpoint가 Step-Audio R1.1에 턴 종료 판단, 추론, 음성 토큰, lead-in을 요청하며, token2wav 디코더가 음성을 만들어 돌려줌" width="700"/></center>

모델 카드와 config.json, `serving/server.py` 를 기준으로 직접 그린 구성도입니다.

- **WebSocket endpoint** (`serving/server.py`): 고객 쪽에서 16 kHz, 16-bit mono 오디오를 80 ms 프레임으로 받고, 답변은 24 kHz로 돌려줌. 들어오는 프레임 하나당 답변 프레임을 최대 하나만 내보내기 때문에, 중단 신호가 오면 한 프레임 안에 멈출 수 있음
- **턴 종료 판단 (judge)**: 별도 모델 없이 Step-Audio R1.1에게 yes/no를 물음 (아래에서 자세히)
- **음성 출력**: R1.1이 만든 음성 토큰을 Step-Audio 2 mini의 token2wav 디코더가 파형으로 바꿈
- **선택 사항인 작은 모델 2개**: streaming 오디오 인코더 **38.7M** (R1.1의 637M 오디오 인코더에서 distillation)와 turn controller **89.0M**. 76.4시간 분량의 합성 2인 대화(Qwen3-32B가 대본 작성, Kokoro-82M이 음성 합성)로 학습했고, 실제 사람 녹음은 들어 있지 않음

정리하면 Duplex는 "speech reasoning LLM을 턴테이킹 오케스트레이션으로 감싼 시스템"입니다. 오디오 연결은 계속 열려 있어서 사용자 입장에서는 full-duplex지만, 그 안의 음성 모델은 여전히 요청 단위로 호출된다는 점이 Haru와 가장 큰 차이입니다.


<a id="turn"></a>
## 3. 한 턴에서 일어나는 일: 듣기, 판단, 추론, 말하기

맨 위 공식 그림의 다섯 단계를 코드와 함께 따라가 보겠습니다.

### (1)~(3) 240 ms 침묵, yes/no 한 토큰, 소리 없는 답변

고객이 **240 ms(80 ms 프레임 3개)** 조용해지면 endpoint는 두 가지를 동시에 합니다.

- 지금까지 들은 고객 음성을 R1.1에 보내면서 "전화 통화의 한쪽을 듣고 있다. 상대가 말을 마쳤는가?"라는 시스템 프롬프트를 붙이고, 추론 블록을 비운 채 **첫 토큰 하나만** 읽음. yes면 끝난 것, no면 이어서 말할 것으로 봄. 한 번 묻는 데 약 0.15 s
- 그와 동시에 답변 생성을 **소리 없이** 시작해 둠(speculative reply). judge가 yes라고 하면 그때부터 들려주고, 고객이 다시 말을 이어 가면 답변을 버림. 고객은 버려진 답변을 듣지 못함

토큰 확률을 읽어서 threshold를 조정하면 더 좋겠지만, 이 vLLM 이미지에서 logprobs를 요청하면 엔진이 죽어서 단어 하나만 읽는다는 솔직한 주석도 붙어 있네요. 그리고 judge가 계속 no라고 해도 침묵이 `--judge-timeout-ms` (기본값 1600 ms)를 넘으면 답변을 들려줍니다.

### (4) 생각하는 동안 lead-in 한 문장

README 설정(`--think-first`)에서는 답변이 항상 **텍스트 추론(`<think>` 블록)을 먼저** 하고, 그 추론을 담은 채로 음성(`<tts_start>` 이후)을 시작합니다. 문제는 추론이 길다는 거죠. 그래서 침묵이 **1.2 s** 이어지면, 같은 R1.1에게 별도로 "생각할 시간이 필요하니, 무엇을 묻는지 언급하면서 정리 중이라는 짧은 문장을 하나 말하라. 답은 말하지 말라"고 요청해서 lead-in을 먼저 들려줍니다. 샘플 기준으로는 "Let me count all the fruits you mentioned to give you the total number." 같은 문장입니다.

1.2 s라는 값의 근거도 공개되어 있습니다. 테스트 질문 100개 안의 240 ms 이상 pause 788개를 재 보니 중앙값 480 ms, 90번째 백분위수 960 ms, 최장 1,440 ms였고, 그래서 질문 중간의 pause에서 lead-in이 튀어나오지 않도록 1.2 s를 기다린다는 것입니다. 즉 **이 테스트 셋의 pause에 맞춘 값** 입니다.

### (5) 답, 그리고 끼어들기

추론이 끝나면 답을 말합니다. 답변 도중 고객 음성이 **240 ms** 이어지면 재생을 멈춥니다. 단순 규칙이라 "네", "음-흠" 같은 맞장구에도 멈출 수 있는데, 이걸 구분하는 데 선택 사항인 89.0M controller를 씁니다. 이 controller는 고객 오디오와 봇 자신의 출력 오디오를 함께 보고 80 ms마다 WAIT, START, STOP, BACKCHANNEL 중 하나를 고르지만, 실제 endpoint에서는 **맞장구와 끼어들기를 구분하는 용도로만** 씁니다. 언제 말을 시작할지는 맡기지 않는데, 이유는 아래 숫자에서 나옵니다.

### "듣는 동안 생각하기"는 꺼져 있다

여기서 오해하기 쉬운 부분이 하나 있습니다. 모델 카드 첫 줄이 "listens while you talk, thinks before it answers"라서 고객이 말하는 동안 미리 추론해 두는 것처럼 읽히는데, **README 설정에서는 그렇지 않습니다.** 추론은 고객 발화가 끝났다고 판단된 뒤에 시작합니다.

RightNow는 실제로 "듣는 동안 추론"을 시도했습니다. 고객이 말하는 동안 2.4 s마다 지금까지의 음성으로 추론 블록을 다시 열고 이어 쓰게 했는데(SHANKS, Chronological Thinking 같은 선행 연구 아이디어를 학습 없이 적용), 결과는 이랬습니다.

| 설정 | 문항 수 | 정답 (텍스트) | 답까지 중앙값 |
| --- | --- | --- | --- |
| 아무것도 이어 쓰지 않음 (기준) | 100 | 95 | 11.2 s |
| 버려진 답변의 추론을 이어 씀 | 70 | 62 | 6.6 s |
| 듣는 동안에도 추론 | 64 | 50 | 7.7 s |
| 마지막에 검산하라고 지시 | 20 | 8 | 1.0 s |
| 메모만 하라고 지시 | 46 | 32 | 7.9 s |

답은 빨라졌지만 정확도가 크게 떨어졌습니다. RESULTS.md의 설명은 "끝나지 않은 질문으로 한 추론은 이른 결론을 품고 있고, 모델은 그 결론을 믿는다"는 것인데요. 상담에 그대로 옮기면, 고객이 "환불하고 싶은데요"까지만 말한 시점에 이미 환불 절차로 결론을 내 버리고 뒤에 붙은 "근데 사실 교환이 되는지 먼저 알고 싶어요"를 제대로 반영하지 못하는 상황입니다. 그래서 이 코드는 플래그 뒤에 꺼진 채로 남아 있습니다. 선행 연구들은 이걸 학습으로 해결한다고 하니, 학습 없이 프롬프트만으로는 어렵다는 꽤 쓸모 있는 실패 기록이라고 생각합니다.


<a id="results"></a>
## 4. 숫자로 보기: 1.0 s와 9.2 s 사이

### 측정 조건부터

먼저 조건을 짚고 가야 합니다. 2026-11-30에 GPU 8장 서버에서, GPU 1장당 R1.1 한 copy, copy당 동시 caller 4명으로, **Big Bench Audio 100문항** (카테고리당 25문항)을 실시간으로 흘려 넣어 측정했습니다. 시간은 질문 녹음이 끝난 시점부터 셉니다.
채점은 리더보드의 judge가 아니라 **자체 parser** (답변의 마지막 valid/invalid, yes/no, 숫자를 읽음)라서 리더보드 수치와 직접 비교할 수 없다고 명시되어 있습니다. 그리고 Big Bench Audio는 논리 퍼즐, 개수 세기, 길 찾기 같은 **추론 문제** 이지 상담 대화가 아니라는 점도 기억해 둘 필요가 있습니다.

| 항목 | 결과 |
| --- | --- |
| 정답 (답변 텍스트 기준) | 96 / 100 |
| 정답 (답변 음성을 Whisper large-v3로 받아 적은 기준) | 86 / 100 |
| 첫 소리까지 | 중앙값 1.0 s, p90 1.3 s |
| 답 자체까지 | 중앙값 9.2 s |
| 고객이 false start를 들은 문항 | 2 / 100 |
| 음성 답변의 단어 오류 (Whisper) | 1,396단어 중 1.4% |
| 같은 테스트, 말하기 전 추론 없이 (텍스트 기준) | 65 / 100 |

추론 없이 65, 추론하면 96. 31문항 차이가 이 시스템이 "생각하고 답하기"를 고집하는 이유입니다. 대신 그 대가가 9.2 s이고, 1.0 s라는 헤드라인 숫자는 **답이 아니라 lead-in의 첫 소리** 라는 점을 꼭 구분해서 봐야 합니다.

<center><img src="/assets/materials/LLM/duplex_compare/dc_03.png" align="center" alt="상담 통화 타임라인 비교: 위는 프레임 단위 모델이 고객 발화 중 맞장구를 치고 발화가 끝나자 바로 답하는 모습, 아래는 Duplex가 240 ms 뒤 판단하고 1.0 s에 lead-in을 말한 뒤 추론 침묵을 거쳐 9.2 s에 답하는 모습" width="700"/></center>

두 설계를 통화 타임라인으로 비교해 본 개념도입니다. 위쪽(A)의 위치는 예시일 뿐이고(Haru는 턴 전환 지연을 보고하지 않았습니다), 아래쪽(B)의 1.0 s와 9.2 s는 README 설정의 측정 중앙값입니다. 아래쪽에서 lead-in이 끝난 뒤 답이 나오기 전까지 **빗금 친 침묵 구간** 이 상담에서 가장 신경 쓰이는 부분입니다. 공개 샘플 녹음에서는 이 침묵이 잘려 있고, 표에 따로 0.2~4.6 s가 빠져 있다고 적혀 있습니다.

### 96과 86의 차이: 짧은 단어

텍스트로는 맞았는데 들어 보면 틀린 10문항의 원인도 공개되어 있습니다. 모델이 "ten" 같은 **한 단어짜리 답에 아주 짧은 소리(최소 0.16 s)만 할당** 한다는 것이고, 디코더 문제가 아니라 모델 쪽 문제라고 합니다. 상담에서 가장 중요한 게 금액, 날짜, 주문번호 같은 짧은 정보라는 걸 생각하면 가볍게 넘길 수 없는 대목입니다.

### 턴 종료를 누가 판단하나

판단 주체별 비교도 있습니다. 합성 대화에서 뽑은 100개 고객 턴, 동시 3개 기준입니다.

| 누가 판단하나 | 깔끔한 턴 | 첫 소리 중앙값 / p90 | 고객이 봇 소리를 일찍 들은 턴 |
| --- | --- | --- | --- |
| 고정 640 ms 침묵 | 96 | 1,523 / 1,709 ms | 4 |
| 작은 controller | 44 | 1,258 / 1,737 ms | 55 |
| 음성 모델 yes/no (prompt v1) | 95 | 1,178 / 1,639 ms | 5 |
| 음성 모델, 더 엄격한 문구 (prompt v2) | 98 | 1,353 / 1,699 ms | 2 |

학습한 controller는 문장 중간 pause에서 너무 자주 말을 시작해서(55턴) 탈락했고, **문장의 의미를 아는 33B 모델에게 직접 묻는 쪽** 이 고정 침묵보다 빠르면서 비슷하게 깔끔했습니다. 오프라인으로 재 보면 문장이 끊긴 pause의 85%(v1) ~ 92%(v2)에서 기다렸고, 끝난 턴의 84%(v1) 또는 54%(v2)를 바로 넘겨줬다고 합니다. 엄격하게 물을수록 덜 끼어드는 대신 늦게 답하는, 익숙한 trade-off죠.

맞장구 구분 controller는 학습에 쓰지 않은 목소리와 시나리오의 합성 대화에서 "음-흠"을 끼어들기로 보지 않은 경우가 989번 중 871번, 실제 끼어들기를 잡은 경우가 566번 중 507번이었습니다. 단순 음량 규칙은 989번 중 0번이었다고 하니 차이가 꽤 큽니다.

### 추론을 자르면 더 나빠진다

<center><img src="/assets/materials/LLM/duplex_compare/dc_04.png" align="center" alt="말하기 전 허용한 추론 토큰 수에 따른 정답 수: 0개 67, 64개 46, 128개 45, 256개 66, 512개 79, 2048개 95" width="580"/></center>

RESULTS.md의 추론 예산 실험(동시 caller 1명, 텍스트 기준)을 직접 그린 그래프입니다. 추론을 64~128 토큰에서 자르면 아예 추론하지 않은 것(67)보다 **20문항 이상 떨어집니다.** "지연을 줄이려고 추론을 짧게 끊자"는 직관적인 타협이 오히려 최악이라는 뜻이라, 상담 봇에서 응답 시간 SLA를 맞추려고 reasoning budget을 줄일 때 꼭 따로 검증해야 할 부분입니다.


<a id="compare"></a>
## 5. Haru-4B와 나란히 놓기

Haru 쪽 값은 이전 글에서 정리한 것이고, 라이선스, 메모리, 언어는 이번에 모델 카드에서 다시 확인했습니다.

| 항목 | Haru-4B | RightNow Duplex v0 |
| --- | --- | --- |
| 정체 | 새로 사전학습한 full-duplex 음성 베이스 모델 | 기존 speech reasoning 모델(Step-Audio R1.1)을 감싼 서빙 레이어 + 작은 모델 2개 |
| 듣기와 말하기 | 한 모델이 133 ms(7.5 Hz) 프레임마다 고객 음성을 받고 자기 음성과 텍스트를 동시에 냄 | 연결은 80 ms 프레임으로 항상 열려 있고, 음성 모델은 judge, 답변, lead-in 요청을 턴 단위로 받음 |
| 턴 종료 판단 | 모델이 매 프레임 스스로 (별도 모듈 없음) | 240 ms 침묵 후 음성 모델에 yes/no 한 토큰 (약 0.15 s) |
| 추론 위치 | 별도 추론 단계 없음, 4B 백본이 바로 말함 | 고객 발화 종료 후, 말하기 전에 텍스트로. 듣는 중 추론은 꺼 둠 |
| 지연 | 시스템 처리 M1 Max 약 65 ms(+프레이밍 최대 133 ms), B300 약 15 ms. 턴 전환 지연은 미보고 | 첫 소리 중앙값 1.0 s / p90 1.3 s, 답 자체 중앙값 9.2 s |
| 맞장구와 끼어들기 | 학습된 모델이 처리 (데모로만 제시) | 고객 발화 240 ms면 중단, 선택 controller가 맞장구 구분 (871/989, 507/566, 합성 데이터) |
| 추론, 정답률 | 공개 벤치마크 없음 | Big Bench Audio 100문항 96(텍스트) / 86(음성), 자체 채점 |
| 언어 | 160개 이상 언어로 학습, 주요 9개 언어에 한국어 포함 | 영어만, 합성 caller로만 측정 |
| 하드웨어 | NVIDIA GPU 약 12 GB, Apple Silicon(MLX) 구현도 있음 | 가중치 62.4 GiB, copy당 GPU 1장, 이 지연에서는 GPU당 통화 1개 |
| Tool calling | 없음 | Duplex endpoint에는 없음 |
| 라이선스 | Apache-2.0 | Apache-2.0 (Step-Audio R1.1도 Apache-2.0) |
| 성숙도 | 연구용 베이스 모델, 지시 따르기 없음 | preview, 실사용자 테스트 없음 (한 사람이 일부 답변을 들어 본 수준) |

한 줄로 줄이면, **Haru는 "말의 타이밍"을 모델 안에 넣었고, Duplex는 "말의 내용"을 큰 모델에 맡기고 타이밍은 바깥에서 오케스트레이션했다** 고 볼 수 있습니다. 그래서 강점과 약점도 정확히 반대입니다. Haru는 맞장구와 겹침 발화가 자연스러운 대신 무엇을 말하는지는 믿기 어렵고, Duplex는 답의 정확도는 높은 대신 답까지 수 초를 기다려야 하고 맞장구는 controller가 거르는 수준입니다.

재미있는 건 StepFun의 Mind-Paced Speaking 논문이 바로 이 간극을 노린다는 점입니다. 추론하는 뇌와 말하는 뇌를 나눠서 "생각하면서 말하기"를 하자는 건데, Duplex의 lead-in도 같은 R1.1에 별도 요청을 하나 더 보내 "생각하는 동안 말하기"를 흉내 낸 것이라 비슷한 방향의 실용적인 근사라고 볼 수 있겠습니다. (Duplex의 README 설정이 R1.1 체크포인트의 dual-brain 경로를 쓰는지는 공개 자료로 확인하지 못했습니다. 코드상으로는 한 모델에 think-first로 요청하는 방식입니다.)


<a id="local"></a>
## 6. 직접 돌려볼 수 있을까?

결론부터 말하면 **이번에는 실행하지 않았습니다.** 제 환경(RTX 5060 Ti 16 GB, Windows)과 요구 사항의 차이가 너무 큽니다.

- Step-Audio R1.1 가중치만 62.4 GiB로, 16 GB VRAM에는 BF16 그대로 올라가지 않음. 공개된 양자화 버전에 대한 언급도 없음
- StepFun 모델 카드의 요구 사항은 Linux, CUDA GPU(4장의 L40S/H100/H800/H20에서 테스트)이고, 기본 실행 예시는 tensor parallel 4. RightNow의 launch 스크립트는 이걸 GPU 1장(tensor parallel 1)으로 바꿔 돌림
- 전용 vLLM Docker 이미지가 필요하고, RightNow도 측정에 쓴 GPU 세대(compute target sm_103a)에서 컴파일 커널이 안 돌아 Inductor를 끄는 등 우회 설정을 했다고 기록함. 시작 직후 첫 답변이 약 80 s 멈추는 현상도 있음

그래서 아래는 모델 카드에 적힌 연결 방식을 옮긴 것이고, 실행 결과는 싣지 않았습니다. endpoint를 띄운 뒤 `ws://127.0.0.1:8765/ws` 에 접속해서 세션 시작 메시지를 보내고, 이후로는 16 kHz, 16-bit mono 오디오를 80 ms 프레임(2,560 bytes)으로 계속 보내면 24 kHz 오디오와 transcript 이벤트가 돌아오는 구조입니다.

```json
{"type": "session.start", "endpointing": "judge"}
```

GPU가 없을 때를 위해 가짜 모델로 endpoint 로직만 점검하는 `python -m tests.test_listen_think` 가 있긴 한데, 이 테스트는 꺼져 있는 "듣는 동안 추론" 경로의 배관을 확인하는 용도라서 이 글의 관심사와는 거리가 있어 돌리지 않았습니다. 가난한 영세 개발자에게 62.4 GiB는 역시 높은 벽이네요.


<a id="aicc"></a>
## 7. AICC 관점: 어떤 상담에 어떤 설계가 맞을까

### 1초는 빠른 걸까?

사람끼리의 대화 기준부터 보겠습니다. Stivers et al. (PNAS, 2009)는 10개 언어의 대화를 비교해서, 모든 언어가 겹침과 침묵을 함께 최소화하는 방향으로 턴을 주고받고 언어별 평균 간격은 전체 언어 평균에서 250 ms 범위 안에 모여 있다고 보고했습니다. Levinson & Torreira (2015)의 리뷰는 턴 사이 간격이 대략 200 ms 수준인 반면 발화를 만들어 내는 데는 600 ms 이상이 걸리기 때문에, 사람은 상대 말이 끝나기 전에 끝을 예측하고 답을 준비한다고 정리합니다.

이 기준으로 보면 Duplex의 첫 소리 1.0 s는 일상 대화의 턴 간격보다 확실히 느립니다. 다만 상담원도 어려운 문의에는 "네, 잠시만요, 확인해 보겠습니다"로 먼저 턴을 받고 시스템을 조회하죠. Duplex의 lead-in은 정확히 이 역할을 하는 셈이라, **첫마디는 "턴을 받았다"는 신호, 답은 별도의 지연 지표** 로 나눠 보는 게 맞습니다. 문제는 그 뒤의 침묵인데, 사람 상담원이라면 조회하는 동안 "지금 가입 내역 보고 있어요" 같은 진행 멘트를 넣거나 보류 안내를 하겠지만, Duplex는 lead-in 한 문장 이후 답까지 말이 없습니다. 전화에서 수 초의 무음은 고객이 "끊겼나?" 하고 되묻게 만드는 구간이라, 상담에 쓴다면 진행 멘트나 보류음을 넣는 설계가 따로 필요해 보입니다.

### 상담 유형별로 나눠 보면

| 상담 유형 | 예시 | 맞는 설계 |
| --- | --- | --- |
| 단순 조회, FAQ | 배송 상태, 영업시간, 잔액 확인 | 빠른 맞받아치기 쪽. 답이 백엔드 조회 한 번으로 정해지니 수 초의 추론은 과함. 대신 tool calling과 지시 따르기가 필수라 현재의 Haru 베이스 모델로는 부족하고, 결국 managed 실시간 음성 서비스나 cascade + 빠른 턴테이킹이 현실적 |
| 정책이 얽힌 판단 | 약관 예외가 걸린 환불, 요금제 변경 시 위약금 계산, 여러 조건이 겹친 보상 기준 | 생각하고 답하기 쪽. 추론 없이 65, 추론하면 96이었던 것처럼 판단 정확도가 중요함. 다만 BBA는 논리 퍼즐이라 상담 정책 추론에서 같은 이득이 날지는 직접 재 봐야 함 |
| 단계별 트러블슈팅 | 공유기 재부팅 안내, 앱 오류 진단 | 섞어 쓰기. 고객이 단계를 따라 하는 동안은 짧은 맞장구와 빠른 응답이, 원인을 좁히는 순간에는 추론이 필요함 |
| 감정이 실린 불만 응대 | 장시간 불만 토로 | 맞장구와 끼어들기 처리가 핵심. 9 s 침묵은 오히려 역효과 |

결국 한 통화 안에서도 두 모드가 다 필요합니다. 빠른 계층이 맞장구, 끼어들기, "확인해 보겠습니다"를 맡고, 느린 계층이 정책 추론과 tool 호출을 맡는 구조를 생각해 볼 수 있는데요. Duplex가 lead-in으로, Mind-Paced Speaking이 dual-brain으로 각자 다른 방식으로 이 방향을 보여주고 있다고 생각합니다(이건 공개 자료를 바탕으로 한 제 해석입니다).

### Managed 실시간 음성 서비스와의 관계

Microsoft Learn 문서 기준으로 정리하면, Azure의 **Voice Live API** 는 음성 인식, 생성형 AI, TTS를 하나의 인터페이스로 묶은 fully managed speech-to-speech API로, 노이즈 억제, 에코 캔슬링, 끼어들기 감지, end-of-turn 감지, function calling을 제공하고 컨택센터를 주요 시나리오로 듭니다. 이벤트 구조는 Azure OpenAI Realtime API와 호환되도록 설계되었다고 하고요.
Azure OpenAI의 **GPT Realtime API** 문서는 이 API가 turn 기반이라 사용자 발화에 의해 끊기고 응답을 생성하는 동안 짧게 침묵할 수 있다고 설명하면서, 턴 경계가 필요 없는 경우에는 GPT-Live API를 안내합니다. 연결 방식은 WebSocket, WebRTC, SIP입니다.

흥미로운 건 managed 서비스 쪽도 "턴 기반 + 턴테이킹 기능"과 "턴 경계 없는 실시간"을 구분해서 제공한다는 점입니다. Haru와 Duplex가 보여주는 두 설계 축이 상용 서비스에서도 그대로 나타나는 셈이죠. 오픈 모델은 가중치를 직접 다루고 음성을 자체 인프라 밖으로 내보내지 않을 수 있다는 장점이, managed 서비스는 tool 연동, 음향 처리, 운영을 이미 갖추고 있다는 장점이 있습니다. 어느 쪽이든 기능 목록은 출발점일 뿐이고, 자사 시나리오로 재 보는 수밖에 없습니다.

### 어떻게 평가할까

[음성 대화 평가](https://myeonghak.github.io/ai%20contact%20center/AICC-%EC%9D%8C%EC%84%B1-%EB%8C%80%ED%99%94-%ED%8F%89%EA%B0%80/) 글의 Full-Duplex-Bench 지표와 [τ-Voice](https://myeonghak.github.io/ai%20contact%20center/AICC-tau-Voice/) 글의 과업 수행 평가를 그대로 쓰되, Duplex 같은 "생각하는" 시스템에는 몇 가지를 더 붙이는 게 좋겠습니다. RightNow도 공개 턴테이킹 벤치마크는 라이선스 문제로 돌리지 않았다고 밝혔으니, 이 부분은 도입하는 쪽이 직접 채워야 합니다.

**1) 대화 역학 (Full-Duplex-Bench 스타일)**

- **Pause handling**: 카드번호, 주소, 생년월일을 불러주다 멈칫하는 한국어 pause를 넣고 봇이 턴을 가져가는 비율을 잼. Duplex는 240 ms 침묵마다 judge를 부르고 1.6 s가 지나면 답변을 그냥 들려주므로, "카드 찾는 중" 같은 긴 침묵에서 특히 확인 필요
- **두 개의 지연**: smooth turn-taking 지연을 "첫 소리(lead-in)"와 "답 자체"로 나눠서 따로 기록함. 하나로 합치면 1.0 s와 9.2 s 중 어느 쪽을 재는지 흐려짐
- **Backchannel / user interruption**: 한국어 맞장구("네", "네네", "아 네", "예")를 봇 발화 중에 주입해서, 240 ms 규칙만 쓸 때와 controller를 켰을 때의 오탐률(맞장구에 멈춤)과 미탐률(정정 요청을 무시)을 비교함
- **추론 중 침묵**: lead-in 이후 무음 길이 분포와, 그 사이에 고객이 "여보세요?"라고 되묻는 비율. 기존 벤치마크에 없는 항목이라 따로 정의해야 함

**2) 과업 수행 (τ-Voice 스타일)**

- Duplex endpoint에는 tool calling이 없으니, 그대로는 τ-Voice의 상담 과업을 돌릴 수 없음. Step-Audio R1.1 chat template 자체에는 tool 스키마를 넣는 분기가 있어 연결을 시도해 볼 여지는 있지만, 동작은 확인되지 않음
- 연결한 뒤에는 **추론 있음/없음** 을 같은 과업에 돌려서, BBA에서 본 65 vs 96 같은 이득이 정책 준수와 과업 성공률에서도 나오는지 확인함. pass^k로 반복 신뢰성까지 보면 좋음
- 음성 정답률은 텍스트 기준과 **"들리는 대로"(ASR 재전사) 기준을 둘 다** 잼. 금액, 날짜, 번호 같은 짧은 답에서 96 vs 86 같은 차이가 나는지가 상담에서는 핵심임

**3) 운영 지표**

- GPU당 동시 통화 수별 첫 소리 지연과 오디오 underrun (RESULTS.md도 이 형식으로 보고함)
- 8 kHz 전화망 음질, 소음, 스피커폰 에코 조건. 학습과 측정 모두 깨끗한 합성 음성이었으므로 필수


<a id="limits"></a>
## 8. 위험 요소와 한계

모델 카드와 RESULTS.md가 직접 밝힌 것과, 상담 관점에서 제가 덧붙이는 것을 나눠 보겠습니다.

**공개 자료가 밝힌 한계**

- **Preview** 임. 답 자체는 약 9 s 뒤에 나오고, lead-in 이후 추론이 끝날 때까지 침묵이 있음
- 한 단어짜리 답은 음성에서 너무 짧게 나옴 (96 vs 86의 원인)
- 이 지연에서는 **GPU 1장당 caller 1명**. 2개 stream에서 들리는 끊김이 한 번, 4개 stream에서는 소리가 더듬거렸다고 함
- **영어, 합성 caller만** 측정했고 실제 사람 화자 테스트는 없음. 한 사람이 일부 답변을 들어 본 수준
- lead-in 대기 1.2 s는 이 테스트 셋의 pause로 정한 값이라 다른 발화에는 다른 값이 필요할 수 있음
- 작은 controller는 문장 중간 pause 580개 중 258개에서 말을 시작해 버려서 "언제 시작할지"는 맡길 수 없음
- 끼어들기로 끊긴 답변을 대화 기록에 남기는 옵션(`--keep-interrupted`)은 작성만 하고 측정하지 않음
- 듣는 동안 추론하기는 학습 없이는 정확도를 떨어뜨려서 꺼 둠

**상담 관점에서 덧붙이는 위험**

- **부분 발화에 대한 반응**: 듣는 동안 추론은 꺼져 있지만, 240 ms pause마다 답변을 소리 없이 미리 시작하고 judge가 yes라고 하면 바로 들려주는 구조임. 오프라인 측정에서 v1 judge는 문장이 끊긴 pause의 약 15%를 놓쳤고, 이 경우 고객 입장에서는 말을 다 하지도 않았는데 봇이 답하는 셈임. 그 답이 "끝나지 않은 질문"에 근거한다는 점에서, RightNow가 꺼 둔 문제와 같은 종류의 위험이 작은 규모로 남아 있음
- **한국어 미검증**: Step-Audio R1.1의 한국어 성능도, judge 프롬프트가 한국어 어미("~했는데요", "~거든요")에서 끝을 잘 판단하는지도 공개 자료로는 알 수 없음. 한국어는 문장 끝에 서술어가 오고 "~는데"처럼 이어지는 어미가 많아서 영어보다 판단이 까다로울 수 있다는 게 제 추측임
- **비용과 용량**: 33.5B 모델을 통화 하나에 GPU 한 장씩 쓰는 구조는 동시 통화가 수백 건인 컨택센터에서는 그대로 확장하기 어려움. RightNow도 더 많은 caller를 받는 건 커널 최적화 호스팅의 영역으로 남겨 둠
- **목소리**: 답변 목소리는 프롬프트 녹음에서 오며, 저장소의 두 녹음은 합성 음성임. 실제 사람 녹음은 동의 없이 쓰지 말라고 명시되어 있음. 상담 서비스라면 "AI와 통화 중" 고지와 함께 법무 검토가 필요함

라이선스는 Duplex 코드와 작은 체크포인트 모두 **Apache-2.0** 이고, NOTICE에 기반 구성요소(Step-Audio R1.1, Step-Audio 2 token2wav, Kokoro-82M, Qwen3-32B, Big Bench Audio, Whisper large-v3)가 모두 Apache-2.0 또는 MIT라고 정리되어 있습니다. Haru와 마찬가지로 상업적 사용 자체는 열려 있는 셈입니다.


<a id="conclusion"></a>
## 9. 마치며

RightNow Duplex를 한 줄로 요약하면 **"턴 단위 speech reasoning 모델을, 그 모델 자신에게 '끝났나요?'를 묻는 방식으로 full-duplex처럼 쓰게 만든 오픈 서빙 레이어"** 입니다.
새 모델을 학습하지 않고도 240 ms 침묵, 한 토큰 판단, 소리 없는 speculative reply, 1.2 s lead-in이라는 조합만으로 첫 소리 1.0 s를 만든 점이 인상적이었습니다. 그리고 그보다 더 마음에 든 건 RESULTS.md의 태도인데요. "듣는 동안 추론하기"가 왜 실패했는지, 추론을 자르면 왜 더 나빠지는지, 짧은 단어가 왜 안 들리는지까지 숫자로 적어 둔 덕분에 이 글을 쓰면서 추측할 부분이 거의 없었습니다.

Haru와 나란히 놓고 보니 정리가 꽤 명확해졌습니다. Haru는 타이밍을 모델 안에 넣었지만 무엇을 말할지가 약하고, Duplex는 무엇을 말할지는 강하지만 타이밍은 규칙과 질문으로 바깥에서 맞춥니다. 상담 콜봇은 둘 다 필요하니, 당분간은 한쪽 오픈 모델을 그대로 쓰기보다 두 설계의 장점을 나눠 맡기는 구조가 현실적인 답이 될 것 같습니다.
개인적으로는 "첫마디 지연"과 "답 지연"을 나눠 재야 한다는 점을 이번에 제대로 체감했습니다. 지난 글에서 Haru로 한국어 맞장구 오탐률을 재 보겠다고 했는데, 이번에는 여기에 "lead-in 이후 침묵에 고객이 얼마나 참는가"까지 실험 목록에 올려 두려고 합니다.

----------------


**개선을 위한 여러분의 피드백과 제안을 코멘트로 공유해 주세요.**
**내용에 대한 지적, 혹은 질문을 환영합니다.**  


**출처**  
[RightNowAI/duplex-v0, Hugging Face 모델 카드](https://huggingface.co/RightNowAI/duplex-v0)  
[RightNowAI/duplex-v0, RESULTS.md](https://huggingface.co/RightNowAI/duplex-v0/blob/main/RESULTS.md)  
[stepfun-ai/Step-Audio-R1.1, Hugging Face 모델 카드](https://huggingface.co/stepfun-ai/Step-Audio-R1.1)  
[Step-Audio-R1 Technical Report (arXiv 2511.15848)](https://arxiv.org/abs/2511.15848)  
[Mind-Paced Speaking: A Dual-Brain Approach to Real-Time Reasoning in Spoken Language Models (arXiv 2510.09592)](https://arxiv.org/abs/2510.09592)  
[SHANKS: Simultaneous Hearing and Thinking for Spoken Language Models (arXiv 2510.06917)](https://arxiv.org/abs/2510.06917)  
[Chronological Thinking in Full-Duplex Spoken Dialogue Language Models (arXiv 2510.05150)](https://arxiv.org/abs/2510.05150)  
[higurashi-ai/Haru-4B, Hugging Face 모델 카드](https://huggingface.co/higurashi-ai/Haru-4B)  
[Stivers et al., Universals and cultural variation in turn-taking in conversation, PNAS 106 (2009)](https://doi.org/10.1073/pnas.0903616106)  
[Levinson & Torreira, Timing in turn-taking and its implications for processing models of language, Frontiers in Psychology 6 (2015)](https://doi.org/10.3389/fpsyg.2015.00731)  
[Voice Live API overview, Microsoft Learn](https://learn.microsoft.com/en-us/azure/ai-services/speech-service/voice-live)  
[Use the GPT Realtime API for speech and audio with Azure OpenAI, Microsoft Learn](https://learn.microsoft.com/en-us/azure/foundry/openai/how-to/realtime-audio)  
[Full-Duplex-Bench (arXiv 2503.04721)](https://arxiv.org/abs/2503.04721)  
[τ-Voice (arXiv 2603.13686)](https://arxiv.org/abs/2603.13686)  
