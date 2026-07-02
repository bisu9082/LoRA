# lora — 데이터 효율 프론티어 분석 코드

## 목적
저자원(MENA) 인플루엔자 예측에서 TSFM zero-shot vs LoRA few-shot vs baseline의
데이터 효율 프론티어(최소 현지 데이터량) 정량화.

## 파일
- analysis_main.py : 전체 분석(데이터·WIS·rolling-origin·baseline·TSFM·LoRA)
- proto_run.py : CPU 프로토타입(baseline + Chronos-bolt-tiny zero-shot, 6국)
- proto_lora.py : LoRA 프론티어 PoC(JOR)
- requirements.txt : 의존성

## 데이터
fluenso_master.csv (WHO FluNet, 147국, 2010-2024 주간). target=log1p(H1N1+H3N2+B).

## 실행
- 프로토타입(CPU): `python proto_run.py` , `python proto_lora.py`
- 풀실행(Ku RTX 3090): analysis_main.py의 model을 'amazon/chronos-bolt-small'
  (또는 Chronos-2 / TimesFM 2.5)로 교체, SWEEP 전체, seed>=5 루프, 6국 전체.

## 검증 상태(프로토타입)
- 코드 4단계: V-1 AST OK / V-2 보안 OK / V-3 import OK / V-4 실행 OK
- 모델: chronos-bolt-tiny (예비). 최종은 3090에서 대형 모델 + 다중시드.
