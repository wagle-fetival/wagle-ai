import os

os.environ["SKIP_MODEL_LOAD"] = "1"

from fastapi.testclient import TestClient

import main

test_client = TestClient(main.app)


class FakeClassifier:
    def __init__(self, scores=None, error=None):
        self._scores = scores or {}
        self.error = error

    def scores(self, text):
        if self.error:
            raise self.error
        return self._scores


def test_judge_clean():
    result = main.judge("공연 최고", {"악플/욕설": 0.02, "clean": 0.97})
    assert result.blocked is False


def test_judge_blocked():
    result = main.judge("나쁜 말", {"악플/욕설": 0.91, "기타 혐오": 0.3, "clean": 0.05})
    assert result.blocked is True
    assert result.label == "악플/욕설"
    assert result.score == 0.91


def test_judge_below_threshold():
    result = main.judge("애매한 말", {"악플/욕설": 0.4, "clean": 0.6})
    assert result.blocked is False
    assert result.label == "악플/욕설"


def test_health():
    response = test_client.get("/health")
    assert response.status_code == 200
    assert response.json()["status"] == "ok"


def test_moderate_without_model_passes():
    main.classifier = None
    response = test_client.post("/moderate", json={"text": "아무 문장"})
    assert response.json()["blocked"] is False


def test_moderate_blocked():
    main.classifier = FakeClassifier(scores={"악플/욕설": 0.95, "clean": 0.01})
    response = test_client.post("/moderate", json={"text": "나쁜 말"})
    body = response.json()
    assert body["blocked"] is True
    assert body["label"] == "악플/욕설"


def test_moderate_clean():
    main.classifier = FakeClassifier(scores={"악플/욕설": 0.01, "clean": 0.99})
    response = test_client.post("/moderate", json={"text": "공연 미쳤다"})
    assert response.json()["blocked"] is False


def test_moderate_error_passes():
    main.classifier = FakeClassifier(error=RuntimeError("boom"))
    response = test_client.post("/moderate", json={"text": "아무 문장"})
    assert response.json()["blocked"] is False


def test_soften_praise_changes_praise():
    assert "미친" not in main.soften_praise("와 이 부스 미친 맛이다")
    assert "미쳤" not in main.soften_praise("미쳤다 개쩐다")
    assert "쩐다" not in main.soften_praise("미쳤다 개쩐다")
    assert "지린" not in main.soften_praise("진짜 지린다")


def test_soften_praise_keeps_insults():
    assert "미친놈" in main.soften_praise("저 미친놈 뭐야")
    assert "미친 새끼" in main.soften_praise("저 미친 새끼")
    assert "수준 떨어지네" in main.soften_praise("수준 떨어지네")


def test_soften_praise_keeps_normal_sentence():
    assert main.soften_praise("떡볶이 부스 줄 너무 길어요") == "떡볶이 부스 줄 너무 길어요"
    assert main.soften_praise("개가 귀엽다") == "개가 귀엽다"


class RecordingClassifier:
    def __init__(self):
        self.seen = None

    def scores(self, text):
        self.seen = text
        return {"악플/욕설": 0.01, "clean": 0.99}


def test_moderate_sends_softened_text_to_model():
    recorder = RecordingClassifier()
    main.classifier = recorder
    test_client.post("/moderate", json={"text": "와 이 부스 미친 맛이다"})
    assert "미친" not in recorder.seen
