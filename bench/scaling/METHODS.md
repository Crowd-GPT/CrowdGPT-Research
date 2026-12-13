# Gradient 전송 실험

## 재현

이 디렉터리에서 python packets.py gpt random k2 를 실행한다. K2는 PYTORCH_ALLOC_CONF=expandable_segments:True 로 실행했다. 모델 폴더 gpt와 k2에는 config.json, tokenizer.json, model.safetensors가 필요하다. GPT-2는 openai-community/gpt2, K2는 IFM/K2-Horizon-0.9B (6b4f28e81b8a77c8b44465a93a452eea198d4ceb)를 사용했다. K2의 단일 shard를 model.safetensors로 저장하고 원본 configuration_k2_horizon.py와 modeling_k2_horizon.py도 사용했다. K2의 로컬 모델 코드를 신뢰하는 환경에서만 실행한다. 입력은 bench/scaling의 edu4096.json과 train.npy다. 모델 파일과 데이터는 결과 압축 파일에 포함하지 않았다.

실측 CSV가 있으면 GPU 없이 python project.py, python charts.py, python audit.py 순으로 결과를 만들 수 있다. numpy, matplotlib이 필요하다. 모델 측정에는 torch, torchao, transformers, tokenizers, zstandard가 추가로 필요하다.

## 측정

FineWeb-Edu 텍스트를 모델별로 다시 토큰화했다. 각 라운드마다 겹치지 않는 64개 시퀀스에서 처음 1, 16, 64개의 prefix를 사용했다. 시퀀스당 256개 토큰을 예측했다. dropout 없이 BF16 autocast와 FP32 gradient 누적을 사용했다. 모델 파라미터는 고정했으며 optimizer 업데이트는 없다. random은 GPT-2 seed 42, 다른 두 모델은 pretrained다.

로컬 평균 gradient를 BF16으로 반올림해 FP32 잔차에 더했다. 각 16개 블록에서 제곱합이 큰 순서로 1, 2, 4, 8개를 남기거나 전체를 전송했다. 블록 길이는 128개이며 마지막 그룹은 0으로 채웠다. 전역 scale 하나를 사용했다. NVFP4 값, 블록 scale, 전역 scale, sparse 인덱스를 한 프레임으로 Zstd 1 압축했다. 압축 해제 후 바이트 동일성을 확인했다. FP32 잔차는 입력에서 수신측 BF16 복원값을 뺀 값이다. 각 조건에서 0부터 시작했다. 잔차 지표는 전송 직후 L2 norm을 전송 전 입력의 L2 norm으로 나눈 값이다. 손실이나 수렴률은 측정하지 않았다.

각 CSV의 keep16은 전송하는 블록 수다. refresh.csv만 네 번째 전송에서 표기된 기존 개수 대신 16개 전부를 보냈다. measured.csv는 첫 라운드와 이후 3회의 평균을 나누어 표시한다. CPU 시간은 Zstd 압축과 복원을 더한 GB당 시간의 중앙값이다. 짧은 EF 구간이 장기 정상 상태를 대표한다고 볼 근거는 없다.

## 네트워크 근사

이전 network.py의 고속 트리, seed 42, 128회 표본을 사용한다. 다운로드 100~2,000 Mbps, 업로드는 그 1/3, 실효 25~200 TFLOPS다. 두 분포는 독립적인 절단 Pareto이며 지수는 각각 1.6과 1.15다. 신뢰 노드 10 Gbps, fan-out 16, Root 25 Gbps다. GPU 처리량에 비례한 토큰 배분을 가정한다. 모델 P개에 100P 토큰, 600P² FLOPs를 사용한다. 각 단계는 동기식이며 계층별 통신을 순차 합산한다.

proxy별 실측 압축률과 초/GB를 평균 로컬 토큰의 log₂ 축에서 선형 보간하고 범위 밖에서는 끝값을 유지한다. 실제 수백만 토큰의 압축률에는 불확실성이 크다. 상위 링크는 50% 전송 NVFP4로 고정하고 추가 Zstd를 적용하지 않는다. 각 워커에 대응하는 병렬 디코더를 가정한다. 다운로드는 모든 링크에서 dense NVFP4 (0.5625 B/parameter) 또는 별도 BF16 열 (2 B/parameter)을 사용하며 Zstd는 없다. raw는 업로드의 추가 무손실 압축을 생략한다. dense48은 48번째마다 모든 계층에서 sparse를 dense NVFP4로 대체하고 워커에는 일반 dense 측정치를 근사 적용한다. fp32extra48은 48번째마다 계층별 FP32 잔차 패킷을 추가한다. 주기 변경에 따른 후속 압축률 변화는 무시한다.

시간은 일, 트래픽은 모든 링크의 양방향 합계(십진 PB)다. 총 시간은 시행별 합계의 중앙값이며 각 열의 중앙값 합과 미세하게 다를 수 있다. VRAM, offload, 양자화와 패킷 조립, 장애, 검증 작업, 신뢰 노드의 합산 및 optimizer 비용은 제외했다. 실제 인터넷 실측이나 학습 완료 보장이 아니다.
