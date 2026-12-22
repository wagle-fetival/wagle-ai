# wagle-ai

Wagle 응원 채팅 AI 욕설·혐오 표현 검열 서버 (FastAPI + Hugging Face 모델)

## 구조
- wagle-server가 키워드 필터로 1차 검사
- 통과한 문장만 `POST http://wagle-ai:8000/moderate`로 보내서 AI 모델이 2차 검사
- 모델: [smilegate-ai/kor_unsmile](https://huggingface.co/smilegate-ai/kor_unsmile) (KcBERT 기반, 한국어 혐오 표현 데이터셋 UnSmile로 학습된 다중 라벨 분류 모델)
- 라벨: 여성/가족, 남성, 성소수자, 인종/국적, 연령, 지역, 종교, 기타 혐오, 악플/욕설, clean
- clean을 뺀 라벨 중 가장 높은 확률이 `MODEL_THRESHOLD`(기본 0.5) 이상이면 차단
- 모델은 Docker 빌드 때 이미지에 넣어서, 서버 실행 중에는 외부 접속 없이 동작
- 추론 실패 시 차단하지 않고 통과 (채팅이 멈추지 않게)

## API
`POST /moderate`
```json
{ "text": "검사할 문장" }
```
응답
```json
{ "blocked": true, "word": "[악플/욕설] 검사한 문장", "label": "악플/욕설", "score": 0.93 }
```

`GET /health` → `{"status": "ok", "model": true, ...}`

## 로컬 실행
```
pip install -r requirements.txt
uvicorn main:app --reload
```
처음 실행 때 모델(약 440MB)을 내려받아요. http://localhost:8000/docs 에서 테스트

## 테스트
```
pip install pytest httpx
SKIP_MODEL_LOAD=1 pytest -q
```

## 배포
- 학교 서버에서 wagle-server와 같은 Docker 네트워크(`wagle-server_default`)에 붙어서 동작
- 외부 포트는 열지 않음 (백엔드만 호출 가능)
- main 브랜치 push 시 GitHub Actions로 자동 배포
- 차단 기준은 서버 `~/wagle-ai/.env`의 `MODEL_THRESHOLD`로 조정
