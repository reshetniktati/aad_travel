"""HITL ДЗ2: approve/reject/edit, тепер виконання через MCP dispatcher."""
from langgraph.types import interrupt
from schemas import HumanDecision
from tools_legacy import BookHotelInput
from trajectory_logger import log_node
from guardrails import sanitize

def build_approval_node(executor):
    @log_node("human_approval","booking")
    async def human_approval_node(state):
        pending=state.get("pending_tool_call")
        if not pending or pending["name"]!="book_hotel":
            return {"stop_reason":"invalid_pending","response":{"answer":"Відсутня операція."},"completed":True}
        tool_args=pending["args"]
        human_response=interrupt({"type":"human_approval","message":"Підтвердіть навчальну симуляцію бронювання",
                                  "tool":"book_hotel","args":tool_args,"allowed_actions":["approve","reject","edit"]})
        # Після resume перевіряємо рішення та оновлені аргументи (код із ДЗ2).
        result=None; reason=None; approved_args=None
        try:
            decision=HumanDecision.model_validate(human_response)
            if decision.action=="reject":
                reason="human_rejected"
            elif state.get("booking_completed",False):
                reason="duplicate_booking_blocked"
            else:
                approved_args=dict(tool_args)
                if decision.action=="edit": approved_args.update(decision.edited_args or {})
                approved_args=BookHotelInput.model_validate(approved_args).model_dump()
                result=await executor.call("booking","book_hotel",approved_args,approved=True)
                if result["status"]!="ok" or result.get("data",{}).get("status")!="confirmed":
                    reason=result.get("error","booking_failed")
        except Exception:
            reason="human_approval_error"
        confirmed=bool(result and result.get("data",{}).get("status")=="confirmed")
        if confirmed:
            data=result["data"]
            answer=f"Симуляція бронювання підтверджена: {data['hotel_name']}, {data['nights']} ночей, {data['total_price_usd']} USD. Реальних платежів немає."
        else:
            answer=f"Бронювання не виконано: {reason}."
        return {"pending_tool_call":None,"booking_completed":confirmed or state.get("booking_completed",False),
                "approved_booking_args":sanitize(approved_args) if confirmed else None,"stop_reason":reason,
                "results":[*state.get("results",[]),*([result] if result else [])],
                "response":{"answer":answer,"confidence":1.0 if confirmed else 0.0,"sources":["mock_booking"] if confirmed else []}}
    return human_approval_node
