# AI프로그래밍 기말 코딩 연습

## 작년 유형으로 시작하기

| 문제에서 요구하는 것 | 독립 실행 노트북 |
|---|---|
| 정수 시퀀스 + self-attention + 이진 분류 | [Transformer](Transformer.ipynb) |
| 같은 데이터 + 순환층 + 이진 분류 | [LSTM](LSTM.ipynb) |

Colab에서 파일 → 노트 열기 → GitHub에서 본인 계정의 비공개 저장소 접근을 허용하거나, GitHub에서 ipynb를 내려받아 Colab에 업로드하세요. 한 파일을 골라 새 런타임에서 모두 실행합니다. 데이터 생성, 모델, 평가가 각각 한 셀입니다. 두 모델 비교 시 데이터 생성 순서·시드·배치 크기·에폭을 유지하세요.

## 올해 공식 실습 찾아보기

사용자가 알려준 범위는 13~24강입니다. 아래는 공식 저장소에 실제로 있는 범위 내 실습입니다. 강의별 파일 수는 다르며 금년 시험 문항은 미확인입니다. 링크는 해당 실습 전체를 Colab으로 엽니다.

| 지문 단서 → 선택 | 공식 실습 |
|---|---|
| 이미지의 클래스 예측 → CNN | [L14_01_CNN](https://colab.research.google.com/github/dearyonghoon/course-ai-programming-2026/blob/main/labs/L14_01_CNN.ipynb) |
| 학습 곡선·로그 비교 → TensorBoard | [L14_02_TensorBoard](https://colab.research.google.com/github/dearyonghoon/course-ai-programming-2026/blob/main/labs/L14_02_TensorBoard.ipynb) |
| 영화 리뷰 긍정/부정 → LSTM | [L16_IMDB_LSTM](https://colab.research.google.com/github/dearyonghoon/course-ai-programming-2026/blob/main/labs/L16_IMDB_LSTM.ipynb) |
| 텍스트 전체의 클래스 → Transformer encoder | [L19_01_Transformer_Encoder_Text](https://colab.research.google.com/github/dearyonghoon/course-ai-programming-2026/blob/main/labs/L19_01_Transformer_Encoder_Text.ipynb) |
| 사전학습 ViT로 이미지 분류 | [L19_02_ViT_CIFAR10_Transfer_Learning](https://colab.research.google.com/github/dearyonghoon/course-ai-programming-2026/blob/main/labs/L19_02_ViT_CIFAR10_Transfer_Learning.ipynb) |
| ViT 전이학습 수정본 | [L19_02_ViT_CIFAR10_Transfer_Learning_fixed_v2](https://colab.research.google.com/github/dearyonghoon/course-ai-programming-2026/blob/main/labs/L19_02_ViT_CIFAR10_Transfer_Learning_fixed_v2.ipynb) |
| 목표 위치에서 관절값 추정 → 역기구학 회귀 | [L19_03_Transformer_Encoder_IK](https://colab.research.google.com/github/dearyonghoon/course-ai-programming-2026/blob/main/labs/L19_03_Transformer_Encoder_IK.ipynb) |
| 과거 관측으로 미래값 직접 예측 → Direct | [L19_04a_Transformer_Decoder_ETTh1_Direct](https://colab.research.google.com/github/dearyonghoon/course-ai-programming-2026/blob/main/labs/L19_04a_Transformer_Decoder_ETTh1_Direct.ipynb) |
| 기준값과의 차이를 예측 → Residual | [L19_04b_Transformer_Decoder_ETTh1_Residual](https://colab.research.google.com/github/dearyonghoon/course-ai-programming-2026/blob/main/labs/L19_04b_Transformer_Decoder_ETTh1_Residual.ipynb) |
| 과거 입력과 디코더를 함께 쓰는 예측 → Encoder–Decoder | [L19_05_Transformer_Encoder_Decoder_ETTh1](https://colab.research.google.com/github/dearyonghoon/course-ai-programming-2026/blob/main/labs/L19_05_Transformer_Encoder_Decoder_ETTh1.ipynb) |
| 단변량 시계열을 패치로 나눔 | [L19_FS_01_Univariate_Patch_Transformer_ETTh1](https://colab.research.google.com/github/dearyonghoon/course-ai-programming-2026/blob/main/labs/L19_FS_01_Univariate_Patch_Transformer_ETTh1.ipynb) |
| 여러 채널을 독립적으로 패치 처리 | [L19_FS_02_Multivariate_CI_Patch_Transformer_ETTh1](https://colab.research.google.com/github/dearyonghoon/course-ai-programming-2026/blob/main/labs/L19_FS_02_Multivariate_CI_Patch_Transformer_ETTh1.ipynb) |
| 채널별 예측에 가역 정규화(RevIN) 추가 | [L19_FS_03_Multivariate_CI_Patch_Transformer_RevIN_ETTh1](https://colab.research.google.com/github/dearyonghoon/course-ai-programming-2026/blob/main/labs/L19_FS_03_Multivariate_CI_Patch_Transformer_RevIN_ETTh1.ipynb) |
| 레이블 없이 가려진 영역의 표현 예측 → I-JEPA | [L20_IJEPA_SSL](https://colab.research.google.com/github/dearyonghoon/course-ai-programming-2026/blob/main/labs/L20_IJEPA_SSL.ipynb) |
| 후보 문구로 이미지 분류 → CLIP / SigLIP | [L21_01_CLIP_SigLIP_ZeroShot](https://colab.research.google.com/github/dearyonghoon/course-ai-programming-2026/blob/main/labs/L21_01_CLIP_SigLIP_ZeroShot.ipynb) |
| 이미지 설명·질문 답변 → BLIP | [L21_02_BLIP_Caption_VQA](https://colab.research.google.com/github/dearyonghoon/course-ai-programming-2026/blob/main/labs/L21_02_BLIP_Caption_VQA.ipynb) |
| 프롬프트로 여러 시각 과제 수행 → Florence-2 | [L21_03_Florence2_Multitask](https://colab.research.google.com/github/dearyonghoon/course-ai-programming-2026/blob/main/labs/L21_03_Florence2_Multitask.ipynb) |
| 잠재분포에서 샘플링·복원 → VAE | [L22_VAE_MNIST](https://colab.research.google.com/github/dearyonghoon/course-ai-programming-2026/blob/main/labs/L22_VAE_MNIST.ipynb) |
| 생성기와 판별기를 교대로 학습 → DCGAN | [L23_01_DCGAN_MNIST](https://colab.research.google.com/github/dearyonghoon/course-ai-programming-2026/blob/main/labs/L23_01_DCGAN_MNIST.ipynb) |
| 사전학습 점진적 GAN 사용 → ProGAN | [L23_02_ProGAN_Pretrained](https://colab.research.google.com/github/dearyonghoon/course-ai-programming-2026/blob/main/labs/L23_02_ProGAN_Pretrained.ipynb) |
| 이미지를 이산 코드북 인덱스로 변환 → VQ-VAE | [L24_VQVAE_Image_Tokens_Playground](https://colab.research.google.com/github/dearyonghoon/course-ai-programming-2026/blob/main/labs/L24_VQVAE_Image_Tokens_Playground.ipynb) |

## 코드 조합 전 점검

- 정수 시퀀스 분류: 입력 (B,T), 정수 범위 0 이상 vocab 미만. 연속형 시계열 (B,T,F)은 Dense 투영을 쓰는 실습에서 시작하세요.
- 이진 분류: Dense(1) 선형 출력 → BCE(from_logits=True) → logit 기준 0. sigmoid 출력 → BCE(from_logits=False) → 확률 기준 0.5.
- 다중 클래스: 정수 레이블이면 SparseCategoricalCrossentropy, one-hot이면 CategoricalCrossentropy. 출력 폭은 클래스 수입니다.
- 잔차 연결: 더할 두 텐서의 마지막 차원을 확인하세요. 시계열 회귀에서는 모델 출력의 예측 길이와 정답 길이까지 대조하세요.
- 학습 전에 입력 4개를 통과시켜 출력 shape를 확인하세요. 검증 데이터는 학습 중 확인하고 테스트 데이터는 최종 평가에 사용하세요.

## 75분 모의코딩 (변형)

0–10분: 지문에서 입력·정답·출력·손실·평가 조건을 적습니다. 10–35분: 길이 30의 이진 시퀀스 분류기를 구현합니다. 35–55분: 같은 분할에서 두 번째 모델을 구현합니다. 55–65분: 학습 로그와 테스트 결과를 비교합니다. 65–75분: 런타임을 재시작하고 모두 실행 후 제출 파일명을 확인합니다. 시험 중 AI 사용은 금지이며 자료 허용 조건은 최신 공지를 따르세요.
