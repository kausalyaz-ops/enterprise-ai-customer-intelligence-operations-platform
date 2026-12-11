import json as json_lib
import sys
from pathlib import Path

import httpx
import pytest
from fastapi.testclient import TestClient

PROJECT_ROOT = str(Path(__file__).resolve().parents[1])
if PROJECT_ROOT not in sys.path:
    sys.path.insert(0, PROJECT_ROOT)

import api
import document_analysis
from document_analysis import (
    ResumeAnalysisError,
    analyze_resume_with_llm,
    load_resume_metadata,
    resume_metadata_summary,
)

client = TestClient(api.app)
RESUME_TEXT = (
    "Jordan Lee\n"
    "Email: jordan@example.com\n"
    "Phone: +1 (415) 555-0101\n"
    "Python developer with 5 years building Python APIs."
)
JOB_DESCRIPTION = "Required: Python APIs. Preferred: Kubernetes."


def valid_model_output():
    match = {
        "criterion": "Python API experience",
        "finding": "match",
        "resume_quote": "building Python APIs",
        "job_requirement_quote": "Required: Python APIs.",
    }
    gap = {
        "criterion": "Kubernetes experience",
        "finding": "gap",
        "resume_quote": "",
        "job_requirement_quote": "Preferred: Kubernetes.",
    }
    return {
        "document_type": "resume",
        "candidate_attributes": {
            "name": None,
            "email": None,
            "phone": None,
            "current_title": "Python developer",
            "years_experience": 5,
            "skills": ["Python"],
            "education": [],
            "certifications": [],
            "work_history_dates": [],
        },
        "job_suitability_score": 72,
        "score_basis": [match, gap],
        "strengths": [match],
        "gaps": [gap],
        "reasoning_summary": "Python API experience is documented; Kubernetes evidence is absent.",
    }


def fake_success_post(captured):
    def post(url, *, headers, json, timeout):
        captured.update(url=url, headers=headers, payload=json, timeout=timeout)
        request = httpx.Request("POST", url)
        return httpx.Response(
            200,
            request=request,
            json={
                "choices": [{"message": {"content": json_lib.dumps(valid_model_output())}}],
                "usage": {"prompt_tokens": 1100, "completion_tokens": 300},
            },
        )

    return post


def test_resume_analysis_validates_evidence_and_redacts_pii_by_default():
    captured = {}
    result = analyze_resume_with_llm(
        RESUME_TEXT,
        JOB_DESCRIPTION,
        api_key="unit-test-key",
        base_url="https://llm.example/v1",
        model="test-model",
        temperature=0.25,
        top_p=0.8,
        post=fake_success_post(captured),
    )

    assert result.analysis.job_suitability_score == 72
    assert result.analysis.candidate_attributes.name == "Jordan Lee"
    assert result.analysis.candidate_attributes.email == "jordan@example.com"
    assert result.analysis.candidate_attributes.phone == "+1 (415) 555-0101"
    assert result.human_review_required is True
    assert result.pii_sent_to_provider is False
    assert captured["payload"]["temperature"] == 0.25
    assert captured["payload"]["top_p"] == 0.8
    final_user_message = captured["payload"]["messages"][-1]["content"]
    assert "jordan@example.com" not in final_user_message
    assert "[EMAIL_REDACTED]" in final_user_message
    assert "Jordan Lee" not in final_user_message


def test_resume_analysis_rejects_unverifiable_evidence_quotes():
    invalid = valid_model_output()
    invalid["score_basis"][0]["resume_quote"] = "Invented experience"
    response_body = {
        "choices": [{"message": {"content": json_lib.dumps(invalid)}}],
        "usage": {"prompt_tokens": 1000, "completion_tokens": 300},
    }

    def post(url, **kwargs):
        request = httpx.Request("POST", url)
        return httpx.Response(200, request=request, json=response_body)

    with pytest.raises(ResumeAnalysisError, match="not present"):
        analyze_resume_with_llm(
            RESUME_TEXT,
            JOB_DESCRIPTION,
            api_key="unit-test-key",
            base_url="https://llm.example/v1",
            model="test-model",
            post=post,
        )


def test_resume_metadata_is_loaded_without_exposing_contacts_in_summary():
    records = load_resume_metadata(Path(__file__).resolve().parents[1] / "Resume Metadata CSV.csv")
    summary = resume_metadata_summary(records)

    assert summary["rows"] == 50
    assert sum(summary["categories"].values()) == 50
    assert "email" not in summary
    assert "phone" not in summary


def test_resume_analysis_endpoint_requires_auth_and_returns_validated_json(monkeypatch):
    monkeypatch.setenv("API_KEY", "resume-test-key")
    monkeypatch.setenv("LLM_API_KEY", "provider-key")
    monkeypatch.setenv("LLM_BASE_URL", "https://llm.example/v1")
    captured = {}
    monkeypatch.setattr(document_analysis.httpx, "post", fake_success_post(captured))

    unauthorized = client.post(
        "/resumes/analyze",
        data={"resume_text": RESUME_TEXT, "job_description": JOB_DESCRIPTION},
    )
    response = client.post(
        "/resumes/analyze",
        headers={"x-api-key": "resume-test-key"},
        data={
            "resume_text": RESUME_TEXT,
            "job_description": JOB_DESCRIPTION,
            "temperature": "0.2",
            "top_p": "0.85",
        },
    )

    assert unauthorized.status_code == 401
    assert response.status_code == 200
    body = response.json()
    assert body["analysis"]["job_suitability_score"] == 72
    assert body["score_use"] == "advisory_only_not_for_automated_employment_decisions"
    assert captured["payload"]["temperature"] == 0.2
    assert captured["payload"]["top_p"] == 0.85


def test_resume_metadata_endpoint_only_returns_aggregate_counts(monkeypatch):
    monkeypatch.setenv("API_KEY", "resume-test-key")
    response = client.get(
        "/resumes/metadata",
        headers={"x-api-key": "resume-test-key"},
    )

    assert response.status_code == 200
    assert response.json()["rows"] == 50
    assert "email" not in response.json()