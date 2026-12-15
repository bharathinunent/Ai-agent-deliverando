"""Wrong values come back as plain messages naming the field and the fix."""

from datetime import date, timedelta
import json
from typing import Any

from langchain_core.messages import AIMessage, ToolMessage
from pydantic import ValidationError
import pytest

from app.agent.graph import ShipmentAgent, _thread_id
from app.tools.input_errors import describe_errors, validation_summary
from app.tools.shipment_actions import CreateShipmentInput
from tests.test_shipment_actions import (
    FakeDeliverando,
    ToolCallingFakeModel,
    make_settings,
    open_api,
    tool_call,
)

VALID: dict[str, Any] = {
    "shipper": "main store",
    "customer_order": "PO-77",
    "recipient_first_name": "Ana",
    "recipient_last_name": "Rojas",
    "recipient_phone": "+56 9 1234 5678",
    "state": "metropolitana",
    "zone": "providencia",
    "address": "Av. Providencia 1234",
    "package_type": "Between 0 and 4 kg",
    "number_of_packages": 2,
    "pickup_date": (date.today() + timedelta(days=1)).isoformat(),
}


def problems_for(**changes: Any) -> list[dict[str, Any]]:
    with pytest.raises(ValidationError) as caught:
        CreateShipmentInput(**{**VALID, **changes})
    return describe_errors(caught.value)


def test_a_short_phone_is_called_a_wrong_phone_number() -> None:
    [problem] = problems_for(recipient_phone="5134343")
    assert problem["field"] == "recipient_phone"
    assert problem["label"] == "Recipient phone"
    assert problem["value"] == "5134343"
    assert "'5134343' is not a valid phone number" in problem["problem"]
    assert "+56912345678" in problem["problem"]


@pytest.mark.parametrize(
    ("changes", "field", "words"),
    [
        ({"sender_phone": "12ab"}, "sender_phone", "not a valid phone number"),
        ({"recipient_email": "ana.example.com"}, "recipient_email",
         "not a valid email address"),
        ({"number_of_packages": 9}, "number_of_packages", "from 1 to 6"),
        ({"number_of_packages": 0}, "number_of_packages", "from 1 to 6"),
        ({"pickup_date": "someday"}, "pickup_date", "not a date I can read"),
        ({"pickup_date": "2020-01-01"}, "pickup_date", "cannot be in the past"),
        ({"customer_order": "   "}, "customer_order", "required"),
        ({"customer_order": "x" * 200}, "customer_order", "too long"),
        ({"custom_weight_kg": "0 kg"}, "custom_weight_kg", "not a valid weight"),
    ],
)
def test_each_wrong_value_gets_its_own_plain_message(
    changes: dict[str, Any], field: str, words: str
) -> None:
    problems = problems_for(**changes)
    assert [p.get("field") for p in problems] == [field]
    assert words in problems[0]["problem"]


def test_several_wrong_values_are_all_reported() -> None:
    problems = problems_for(recipient_phone="5134343", recipient_email="nope")
    assert {p["field"] for p in problems} == {"recipient_phone", "recipient_email"}


def test_a_row_summary_reads_as_one_line() -> None:
    with pytest.raises(ValidationError) as caught:
        CreateShipmentInput(**{**VALID, "recipient_phone": "5134343"})
    assert validation_summary(caught.value).startswith(
        "Recipient phone: '5134343' is not a valid phone number."
    )


@pytest.mark.asyncio
async def test_the_agent_is_told_which_value_is_wrong() -> None:
    api = await open_api(FakeDeliverando())

    def replies() -> Any:
        yield tool_call(
            "prepare_shipment_creation", {**VALID, "recipient_phone": "5134343"}, "p1"
        )
        yield AIMessage(content="The recipient phone 5134343 is not valid.")

    try:
        agent = ShipmentAgent(
            make_settings(), api, model=ToolCallingFakeModel(messages=replies())
        )
        await agent.invoke("Create the shipment", "conv-1", "secret")
        state = await agent._graph.aget_state(
            {"configurable": {"thread_id": _thread_id("conv-1", "secret")}}
        )
    finally:
        await api.close()

    [message] = [m for m in state.values["messages"] if isinstance(m, ToolMessage)]
    result = json.loads(message.content)
    assert result["ok"] is False
    [problem] = result["invalid_fields"]
    assert problem["field"] == "recipient_phone"
    assert "not a valid phone number" in problem["problem"]
    assert "Error invoking tool" not in message.content
