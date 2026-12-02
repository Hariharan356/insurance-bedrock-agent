
import os

# Prevent AWS metadata credential lookup during local unit tests.
os.environ.setdefault("AWS_ACCESS_KEY_ID", "testing")
os.environ.setdefault("AWS_SECRET_ACCESS_KEY", "testing")
os.environ.setdefault("AWS_DEFAULT_REGION", "ap-southeast-2")
os.environ.setdefault("AWS_EC2_METADATA_DISABLED", "true")

from langchain_core.documents import Document
import insurance_agent


def test_claim_eligible():
    result = insurance_agent.check_claim_eligibility.invoke({
        "policy_active": True,
        "incident_covered": True,
        "claim_within_policy_period": True,
        "exclusion_applies": False
    })

    assert result.startswith("ELIGIBLE")


def test_claim_inactive_policy():
    result = insurance_agent.check_claim_eligibility.invoke({
        "policy_active": False,
        "incident_covered": True,
        "claim_within_policy_period": True,
        "exclusion_applies": False
    })

    assert "Policy is inactive" in result


def test_claim_exclusion_applies():
    result = insurance_agent.check_claim_eligibility.invoke({
        "policy_active": True,
        "incident_covered": True,
        "claim_within_policy_period": True,
        "exclusion_applies": True
    })

    assert "policy exclusion applies" in result


def test_claim_amount_calculation():
    result = insurance_agent.calculate_claim_amount.invoke({
        "repair_amount": 50000,
        "deductible": 5000,
        "depreciation": 2000
    })

    assert "43000" in result


def test_negative_claim_amount():
    result = insurance_agent.calculate_claim_amount.invoke({
        "repair_amount": -100,
        "deductible": 5000,
        "depreciation": 2000
    })

    assert "cannot be negative" in result


def test_search_policy_returns_documents(monkeypatch):
    mock_documents = [
        Document(
            page_content="The compulsory deductible is Rs. 5000.",
            metadata={"source": "policy.txt"}
        )
    ]

    monkeypatch.setattr(
        insurance_agent.vector_store,
        "similarity_search",
        lambda question, k: mock_documents
    )

    result = insurance_agent.search_policy.invoke({
        "question": "What is the compulsory deductible?"
    })

    assert "compulsory deductible" in result
    assert "policy.txt" in result
