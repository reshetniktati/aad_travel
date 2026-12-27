"""Plan-and-Execute підграф ДЗ2: той самий Plan/ReplanDecision та кроки
planner → executor → replanner. Адаптовано async та до allowlist planner."""
import json
from langchain_core.messages import HumanMessage, AIMessage, SystemMessage
from langgraph.graph import StateGraph, START, END
from schemas import PlanExecuteState, Plan, ReplanDecision
from config import PLANNER_PROMPT, EXECUTOR_PROMPT, REPLANNER_PROMPT, SYSTEM_PROMPT, MAX_ITERATIONS, MAX_REPLANS, MAX_RAG_CALLS
from safety import check_repeated_tool_call, check_max_steps
from trajectory_logger import log_node
from guardrails import output_guardrail, sanitize

def create_initial_state(query: str, max_iterations: int = MAX_ITERATIONS) -> PlanExecuteState:
    # Початкові поля з ДЗ2; додано safety state ДЗ1.
    return {"messages":[HumanMessage(content=query)],"goal":"","plan":[],"current_step":0,
            "results":[],"completed":False,"iteration_count":0,"max_iterations":max_iterations,
            "replan_count":0,"final_answer":None,"stop_reason":None,"rag_call_count":0,
            "pending_tool_call":None,"booking_completed":False,"approved_booking_args":None,
            "tool_results":[],"last_tool_signature":None,"repeated_tool_calls":0,
            "safety_flags":[],"step_count":0,"max_steps":max_iterations}

def build_graph(llm, executor):
    agent = "planner"
    tools = executor.tools_for(agent)
    planner_llm = llm.with_structured_output(Plan)
    replanner_llm = llm.with_structured_output(ReplanDecision)
    llm_with_tools = llm.bind_tools(tools,parallel_tool_calls=False)
    tools_description = json.dumps([{"name":t.name,"description":t.description,"parameters":t.args} for t in tools],ensure_ascii=False)
    readonly = "\nТільки read-only інструменти зі списку. Не плануй book_hotel; за бронювання відповідає booking."

    @log_node("planner",agent)
    async def planner_node(state):
        response=Plan.model_validate(await planner_llm.ainvoke([SystemMessage(content=PLANNER_PROMPT+readonly+"\n"+tools_description),*state["messages"]]))
        return {"goal":output_guardrail(response.goal),"plan":sanitize(response.steps),"current_step":0,"results":[],
                "completed":False,"iteration_count":0,"replan_count":0,
                "messages":[AIMessage(content=f"Сформовано план: {sanitize(response.steps)}")],"rag_call_count":0}

    @log_node("executor",agent)
    async def executor_node(state):
        step_index=state["current_step"]; plan=state["plan"]; rag_call_count=state["rag_call_count"]
        if check_max_steps(state):
            return {"completed":True,"stop_reason":"max_steps","safety_flags":[*state["safety_flags"],"max_steps"]}
        if step_index>=len(plan): return {"completed":True}
        current_step=plan[step_index]
        prompt=f"Головна ціль: {state['goal']}\nПоточний крок: {current_step}\nПопередні результати: {state['results']}"
        response=await llm_with_tools.ainvoke([SystemMessage(content=EXECUTOR_PROMPT+readonly),HumanMessage(content=prompt)])
        result=output_guardrail(response.text); updates={}
        tool_results=list(state["tool_results"])
        if len(response.tool_calls)>1:
            return {"completed":True,"stop_reason":"parallel_calls_blocked","safety_flags":["parallel_calls_blocked"]}
        if response.tool_calls:
            call=response.tool_calls[0]
            updates=check_repeated_tool_call(state,call)
            if updates.get("stop_reason"):
                return {**updates,"completed":True}
            if call["name"]=="search_knowledge":
                if rag_call_count>=MAX_RAG_CALLS:
                    return {"completed":True,"stop_reason":"max_rag_calls","safety_flags":["max_rag_calls"]}
                rag_call_count+=1
            tool_result=await executor.call(agent,call["name"],call["args"])
            tool_results.append(tool_result)
            result=f"{call['name']}: {json.dumps(tool_result,ensure_ascii=False)}"
            if tool_result["status"]=="blocked":
                updates.update(completed=True,stop_reason=tool_result["error"],safety_flags=[tool_result["error"]])
        step_result=f"Крок {step_index+1}: {result}"
        return {**updates,"current_step":step_index+1,"iteration_count":state["iteration_count"]+1,
                "step_count":state["step_count"]+1,"rag_call_count":rag_call_count,"tool_results":tool_results,
                "results":[*state["results"],step_result],"messages":[AIMessage(content=step_result)]}

    async def finalize_response(state, stop_reason):
        if state.get("safety_flags"):
            text=f"Виконання зупинено: {stop_reason}"
        else:
            prompt=f"Головна ціль: {state['goal']}\nОтримані результати: {state['results']}\nПричина завершення: {stop_reason}\nСформуй відповідь лише з отриманих mock-даних."
            response=await llm.ainvoke([SystemMessage(content=SYSTEM_PROMPT+readonly),HumanMessage(content=prompt)])
            text=output_guardrail(response.text)
        return {"completed":True,"stop_reason":stop_reason,"final_answer":text,"messages":[AIMessage(content=text)]}

    @log_node("replanner",agent)
    async def replanner_node(state):
        if state["completed"]:
            return await finalize_response(state,state["stop_reason"] or "completed")
        if check_max_steps(state):
            return await finalize_response({**state,"safety_flags":["max_steps"]},"max_steps") | {"safety_flags":["max_steps"]}
        current_step=state["current_step"]
        completed_steps=state["plan"][:current_step]; remaining_steps=state["plan"][current_step:]
        prompt=(f"Головна ціль: {state['goal']}\nВиконані кроки: {completed_steps}\nЗалишкові кроки: {remaining_steps}\n"
                f"Результати: {state['results']}\nПерепланування: {state['replan_count']}/{MAX_REPLANS}\nДоступні tools: {tools_description}")
        decision=ReplanDecision.model_validate(await replanner_llm.ainvoke([SystemMessage(content=REPLANNER_PROMPT+readonly),HumanMessage(content=prompt)]))
        message=AIMessage(content=f"Replanner: {decision.action}. Причина: {output_guardrail(decision.reasoning)}")
        if decision.action=="finish":
            result=await finalize_response(state,"replanner_finish")
            return {**result,"messages":[message,*result["messages"]]}
        if decision.action=="replan":
            if state["replan_count"]>=MAX_REPLANS:
                result=await finalize_response(state,"max_replans")
                return {**result,"messages":[message,*result["messages"]]}
            return {"plan":[*completed_steps,*sanitize(decision.updated_steps)],"replan_count":state["replan_count"]+1,"messages":[message]}
        if not remaining_steps:
            return await finalize_response(state,"no_remaining_steps")
        return {"messages":[message]}

    workflow=StateGraph(PlanExecuteState)
    workflow.add_node("planner",planner_node)
    workflow.add_node("executor",executor_node)
    workflow.add_node("replanner",replanner_node)
    workflow.add_edge(START,"planner")
    workflow.add_edge("planner","executor")
    workflow.add_edge("executor","replanner")
    workflow.add_conditional_edges("replanner",lambda state:"end" if state["completed"] else "executor",{"executor":"executor","end":END})
    return workflow.compile()
