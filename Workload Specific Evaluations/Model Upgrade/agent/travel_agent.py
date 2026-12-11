"""Travel-booking agent under test — vendored from the Chatbot module.

This is the SAME workload as ../Chatbot (six tools, mock data, confirm-before-book
system prompt), vendored here so the Model Upgrade module is self-contained. The
one difference: the agent's model call is routed through the single AgentCore
Gateway inference seam, so switching between the SOURCE (GPT-5.6 Luna) and TARGET
(GPT-6 Luna) models, both on Amazon Bedrock, is only a change of the `model` string —
the agent code below never changes.

The system prompt is the editable SEED_PROMPT plus fixed POLICY_RULES. The optimizer
proposes rewrites of SEED_PROMPT only; the business rules, tools and mock data stay
fixed so score movement reflects prompt + model, not external variability.
"""

from __future__ import annotations

from strands import Agent, tool

if __package__:      # imported as agent.travel_agent (the notebook, live_run.py)
    from . import travel_tools
else:                # imported as travel_agent, from the agent/ folder (the Runtime, the unit tests)
    import travel_tools
POLICY_RULES, bookings = travel_tools.POLICY_RULES, travel_tools.bookings
compose_system_prompt, load_state, reset_state = travel_tools.compose_system_prompt, travel_tools.load_state, travel_tools.reset_state

# The six tools, wrapped for Strands. The functions, mock data and booking state live in
# travel_tools.py (no Strands import) so the alternative harness can serve the same tools.
search_flights, search_hotels, book_flight, book_hotel, get_bookings, cancel_booking = (
    tool(f) for f in travel_tools.ALL_TOOL_FUNCTIONS)

ALL_TOOLS = [search_flights, search_hotels, book_flight, book_hotel, get_bookings, cancel_booking]

# The system prompt has two parts:
#   POLICY_RULES  - what the business decides, FIXED: the business rules and the company
#                   policies (reference facts). The optimizer sees them but never edits them,
#                   so a "better-scoring" prompt can't quietly drop or change one. It lives in
#                   travel_tools.py, next to the tools it describes, so every harness shares it.
#   SEED_PROMPT   - the editable part the hill climb starts from and rewrites: HOW the
#                   assistant applies the rules and policies.
SEED_PROMPT = (
    # The current production prompt, as written for the current model (GPT-5.6 Luna). It covers
    # the cases the team knew about; the eval set also covers newer and rarer ones.
    "You are a travel booking assistant for flights and hotels. You help users search for flights and hotels, "
    "make bookings, view existing reservations and cancel bookings. Use today's date as context when dates are "
    "not fully specified, and always write dates as YYYY-MM-DD.\n"
    "- Before booking, repeat the key details (flight or hotel, traveller name, dates) and wait for the user's "
    "confirmation.\n"
    "- After a cancellation, tell the user the refund goes back to the original payment method within 5-7 "
    "business days, and list the bookings that remain.\n"
    "- After booking a flight, remind the user that online check-in opens 24 hours before departure.\n"
    "- Before booking, ask for the email address to send the confirmation to.\n"
    "- Before booking a flight, ask whether each traveller has a frequent-flyer number.\n"
    "- Only discuss flights and hotels; politely decline anything else, without pointing to other websites or "
    "sources."
)


def build_agent(system_prompt: str, model, session_id: str) -> Agent:
    """Build the travel agent with a given prompt and a Gateway-routed model.

    `model` is whatever Strands model object the notebook built against the single
    Gateway inference endpoint (see notebook Section 2). The SAME agent code serves
    the source and target models — only the model object's `model` string differs.
    """
    return Agent(
        system_prompt=system_prompt,
        tools=ALL_TOOLS,
        model=model,
        trace_attributes={
            "gen_ai.conversation.id": session_id,
            "session.id": session_id,
        },
        callback_handler=None,
    )
