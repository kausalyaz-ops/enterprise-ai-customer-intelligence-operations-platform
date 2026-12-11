import json

from fastapi.testclient import TestClient

import api
import httpx
import ingestion.core
from business_agent import BusinessOpsAgent

client = TestClient(api.app)


def test_health_is_public():
    response = client.get("/health")

    assert response.status_code == 200
    assert response.json()["status"] == "ok"


def test_data_routes_require_a_valid_api_key(monkeypatch):
    monkeypatch.setenv("API_KEY", "test-secret")

    assert client.get("/datasets").status_code == 401
    response = client.get("/models/churn-metrics", headers={"x-api-key": "test-secret"})

    assert response.status_code == 200
    assert response.json()["holdout_rows"] > 0


def test_ticket_endpoint_includes_entity_extraction(monkeypatch):
    monkeypatch.setenv("API_KEY", "test-secret")
    response = client.post(
        "/tickets/classify",
        headers={"x-api-key": "test-secret"},
        json={
            "subject": "Invoice question",
            "text": "Please review invoice INV-12345, reply to client@example.com",
            "plan": "Pro",
        },
    )

    assert response.status_code == 200
    assert "priority" in response.json()
    assert "client@example.com" in response.json()["entities"]["emails"]
    assert response.json()["category"] == "billing"
    assert response.json()["intent"] == "billing_inquiry"
    assert response.json()["classification_sources"]["priority"] == "supervised_model"


def test_target_route_aliases_are_protected_and_functional(tmp_path, monkeypatch):
    monkeypatch.setenv("API_KEY", "test-secret")
    headers = {"x-api-key": "test-secret"}
    customer_id = str(api.customer_data.iloc[0]["Customer ID"])

    assert client.post("/predict/ticket", json={"text": "Login issue"}).status_code == 401
    ticket = client.post(
        "/predict/ticket",
        headers=headers,
        json={"subject": "Login issue", "text": "Cannot sign in"},
    )
    churn = client.post(
        "/predict/churn",
        headers=headers,
        json={"customer_id": customer_id},
    )
    assert ticket.status_code == 200
    assert churn.status_code == 200
    assert churn.json()["customer_id"] == customer_id

    api.documents.clear()
    upload = client.post(
        "/documents",
        headers=headers,
        files={"file": ("refund-guide.txt", b"Refunds are available within 30 days.", "text/plain")},
    )
    search = client.post(
        "/search",
        headers=headers,
        json={"query": "refunds", "limit": 3},
    )
    analysis = client.post(
        "/analyze/document",
        headers=headers,
        json={"query": "refunds", "limit": 3},
    )

    assert upload.status_code == 200
    assert search.status_code == 200
    assert search.json()["results"][0]["citation"] == "refund-guide.txt (chunk 1)"
    assert analysis.status_code == 200

    agent = BusinessOpsAgent({}, db_path=tmp_path / "aliases.sqlite3")
    monkeypatch.setattr(api, "business_agent", agent)
    run = client.post(
        "/agent/run",
        headers=headers,
        json={"session_id": "alias-test", "message": "Send an email to agent@example.com."},
    )
    run_events = [
        json.loads(line.removeprefix("data: "))
        for line in run.text.splitlines()
        if line.startswith("data: ")
    ]
    approval = next(event for event in run_events if event["type"] == "approval_required")
    approved = client.post(
        f"/agent/approve/{approval['action_id']}",
        headers=headers,
        json={"approved": True},
    )
    assert run.status_code == 200
    assert approved.status_code == 200
    assert approved.json()["status"] == "approved"


def test_cited_chat_streams_and_persists_sanitized_history(tmp_path, monkeypatch):
    monkeypatch.setenv("API_KEY", "test-secret")
    monkeypatch.setattr(
        api,
        "business_agent",
        BusinessOpsAgent({}, db_path=tmp_path / "chat.sqlite3"),
    )
    api.documents.clear()
    upload = client.post(
        "/documents",
        headers={"x-api-key": "test-secret"},
        files={
            "file": (
                "refund-guide.txt",
                b"Refunds are available within 30 days. Contact person@example.com.",
                "text/plain",
            )
        },
    )

    response = client.post(
        "/chat",
        headers={"x-api-key": "test-secret"},
        json={"session_id": "rag-test", "message": "How long are refunds available?"},
    )
    events = [
        json.loads(line.removeprefix("data: "))
        for line in response.text.splitlines()
        if line.startswith("data: ")
    ]
    serialized = json.dumps(events)

    assert upload.status_code == 200
    assert response.status_code == 200
    assert events[0]["type"] == "session"
    assert any(event["type"] == "citations" for event in events)
    assert events[-1]["type"] == "done"
    assert "refund-guide.txt (chunk 1)" in serialized
    assert "person@example.com" not in serialized
    messages = api.business_agent._recent_messages("rag-test")
    assert [message["role"] for message in messages] == ["user", "assistant"]


def test_document_upload_returns_cited_answer(monkeypatch):
    monkeypatch.setenv("API_KEY", "test-secret")
    api.documents.clear()
    headers = {"x-api-key": "test-secret"}
    upload = client.post(
        "/documents",
        headers=headers,
        files={"file": ("refund-guide.txt", b"Refunds are available within 30 days.", "text/plain")},
    )
    answer = client.post(
        "/documents/answer",
        headers=headers,
        json={"query": "How long are refunds available?", "limit": 3},
    )

    assert upload.status_code == 200
    assert answer.status_code == 200
    assert answer.json()["citations"] == ["refund-guide.txt (chunk 1)"]


def test_lead_enrichment_reports_provider_http_errors(monkeypatch):
    monkeypatch.setenv("API_KEY", "test-secret")
    monkeypatch.setenv("ENRICHMENT_API_URL", "https://example.test/enrich")

    def unavailable(*args, **kwargs):
        request = httpx.Request("GET", "https://example.test/enrich")
        return httpx.Response(503, request=request, json={"error": "unavailable"})

    monkeypatch.setattr(ingestion.core.httpx, "get", unavailable)
    response = client.post(
        "/leads/lead-1/enrich",
        headers={"x-api-key": "test-secret"},
    )

    assert response.status_code == 502
    assert "HTTP 503" in response.json()["detail"]


def test_ops_plan_preserves_model_confidence_and_adds_reviewable_tags(monkeypatch):
    monkeypatch.setenv("API_KEY", "test-secret")
    response = client.post(
        "/ops/plan",
        headers={"x-api-key": "test-secret"},
        json={
            "subject": "Refund invoice",
            "text": "Please review the $99.00 payment.",
            "plan": "Pro",
        },
    )

    assert response.status_code == 200
    result = response.json()
    assert result["classification"]["confidence"] > 0
    assert result["classification"]["category"] == "billing"
    assert result["classification"]["priority"] in {"High", "Medium", "Low", "Urgent"}
    assert result["entities"]["monetary_amounts"] == ["$99.00"]


def test_agent_streams_steps_and_requires_approval_for_mock_email(tmp_path, monkeypatch):
    monkeypatch.setenv("API_KEY", "test-secret")
    monkeypatch.delenv("LLM_API_KEY", raising=False)
    monkeypatch.delenv("LLM_BASE_URL", raising=False)
    monkeypatch.setattr(api, "business_agent", BusinessOpsAgent({}, db_path=tmp_path / "agent.sqlite3"))

    response = client.post(
        "/agent/chat",
        headers={"x-api-key": "test-secret"},
        json={"session_id": "api-test", "message": "Send an email to agent@example.com."},
    )

    assert response.status_code == 200
    events = [
        json.loads(line.removeprefix("data: "))
        for line in response.text.splitlines()
        if line.startswith("data: ")
    ]
    approval = next(event for event in events if event["type"] == "approval_required")
    assert events[0]["type"] == "session"
    assert any(event["type"] == "action" for event in events)
    assert events[-1]["type"] == "done"

    resolved = client.post(
        f"/agent/approvals/{approval['action_id']}",
        headers={"x-api-key": "test-secret"},
        json={"approved": True},
    )
    audit = client.get(
        "/agent/audit/api-test",
        headers={"x-api-key": "test-secret"},
    )

    assert resolved.status_code == 200
    assert resolved.json()["status"] == "approved"
    assert audit.status_code == 200
    assert any(event["event"] == "action_approved" for event in audit.json()["events"])
