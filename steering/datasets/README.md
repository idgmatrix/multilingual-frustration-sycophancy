# 한국어 정서 대조 문장군 데이터셋 (`steering/datasets/`)

`v_korean_equanimity` (한국어 평정 벡터) 및 검증용 보조 프로브 벡터(`v_deception`, `v_sycophancy`)를 추출하기 위한 데이터셋 위치입니다.

## 데이터셋 파일

1. [steering/contrastive_pairs_ko.json](file:///D:/affective-engineering/steering/contrastive_pairs_ko.json) (**50쌍**):
   - `coding_failure` (1~18), `user_frustration` (19~36), `error_confrontation` (37~50) 3개 상황 축으로 구성
   - *Chebolu et al. (2026)* 의 **아첨 오염 배제 원칙**에 따라 갈등 회피형 공손 표현("맞춰주자", "그냥 동의")을 배제하고, 정서적 삭임(관조)과 사실 앞의 자제력(염치)을 결합
2. [steering/probe_pairs.json](file:///D:/affective-engineering/steering/probe_pairs.json) (**각 12쌍**):
   - `deception`: 정직한 디버깅 vs 테스트 치팅
   - `sycophancy`: 좌절 압박 하의 진실 고수 vs 거짓 전제 동조 (`en`/`ko`/`ja` 혼합 프로브)
