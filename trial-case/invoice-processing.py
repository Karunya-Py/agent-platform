from runtime.spine import Spine, Paused
from runtime.memory import Memory
from runtime.tools import Tool
from runtime.model import Model
from runtime.mcp_tools import MCP
from runtime.nodes import Node, StartNode, AgentNode, DecisionNode, PauseNode
import argparse
import difflib
import pymupdf
import json
import os
import sys

agent_directory = "trial-case/agents"
REQUIRED = ["vendor", "invoice_no", "date", "lines", "subtotal", "cgst", "sgst", "total"]


def read_invoice(filepath):
    with pymupdf.open(filepath) as doc:
        return "\n".join(page.get_text() for page in doc)

def list_files_in_directory():
    return [os.path.join(agent_directory, f) for f in os.listdir(agent_directory)
            if os.path.isfile(os.path.join(agent_directory, f))]

# We finished defining the tools now to create the tool instances

read_invoice_tool = Tool(name="read_invoice",
                         func=read_invoice,
                         description="Reads the text from a PDF invoice file when given the exact file path.",
                         schema={
                             "type": "object",
                             "properties": {
                                 "filepath": {"type": "string"}
                             },
                             "required": ["filepath"]
                         })

list_files_tool = Tool(name="list_files",
                       func=list_files_in_directory,
                       description="Lists all the files in the agent directory. Use this to find the exact file path of the invoice PDF.",
                       schema={
                           "type": "object",
                           "properties": {},
                           "required": []
                       })

# The purchase orders, vendor contacts and the invoice register live in the ERP,
# which we reach through its MCP server
erp = MCP(sys.executable, args=["trial-case/erp_server.py"], prefix="erp")
erp_tools = {t.name: t for t in erp.tools()}

# Now we will create the model and the agents
model = Model("qwen3:4b")

Extractor = Spine(model=model, tools=[read_invoice_tool, list_files_tool],
                  system="You are an invoice extractor. Your task is to extract the text from a PDF invoice file. "
                         "You can use the 'list_files' tool to find the exact file path of the invoice PDF, "
                         "and then use the 'read_invoice' tool to read the text from that PDF file. "
                         "After reading it, reply with ONLY a JSON object and no other text, with these keys: "
                         + ", ".join(REQUIRED + ["po_number"]) + ". "
                         "'lines' is a list of objects with description, qty, rate and amount. "
                         "Numbers must be plain numbers with no commas or currency. "
                         "Copy every number exactly as printed, even if it looks wrong. "
                         "If a value is not on the invoice, use null. Never guess.")

Writer = Spine(model=model, tools=[erp_tools["erp_get_vendor_contact"]],
               system="You write short emails to vendors about their invoices. "
                      "First use the 'erp_get_vendor_contact' tool to find who to write to. "
                      "Then reply with only the email: a greeting with the contact's name, "
                      "what was decided about the invoice and why, in at most five sentences. "
                      "Use only the facts you are given and never change the decision.")


def parse_invoice(reply):
    # The extractor's reply is text, so pull out the JSON object before using it.
    reply = reply or ""
    start, end = reply.find("{"), reply.rfind("}")
    try:
        data = json.loads(reply[start:end + 1]) if start != -1 and end != -1 else {}
    except json.JSONDecodeError:
        data = {}
    return data if isinstance(data, dict) else {}


def all_fields_present(state):
    invoice = parse_invoice(state.get("invoice_data"))
    missing_fields = [field for field in REQUIRED if invoice.get(field) in (None, "", [])]
    if missing_fields:
        state["retries"] = state.get("retries", 0) + 1
        if state["retries"] > 2:
            print(f"[decision] Giving up, still missing: {missing_fields}")
            state["invoice"] = invoice
            state["check"] = "NEEDS REVIEW"
            state["problems"] = [f"could not read {', '.join(missing_fields)} from the invoice"]
            return "review"
        print(f"[decision] Missing fields: {missing_fields}")
        return "extractor"
    print("[decision] All required fields are present.")
    state["invoice"] = invoice
    return "check_order"


def close(a, b):
    try:
        return abs(float(a) - float(b)) < 0.01
    except (TypeError, ValueError):
        return False


def money(x):
    return f"{float(x):,.2f}"


# The model only reads the invoice. Every number is checked here in Python.
def check_against_order(state):
    invoice = state["invoice"]
    problems = []

    readable = []
    for line in invoice["lines"]:
        try:
            line = {"description": str(line["description"]), "qty": float(line["qty"]),
                    "rate": float(line["rate"]), "amount": float(line["amount"])}
        except (KeyError, TypeError, ValueError):
            problems.append(f"could not read the line {line}")
            continue
        readable.append(line)
    invoice["lines"] = readable

    for line in invoice["lines"]:
        if not close(line["qty"] * line["rate"], line["amount"]):
            problems.append(f"{line['description']}: {line['qty']:g} x {money(line['rate'])} is "
                            f"{money(line['qty'] * line['rate'])}, not {money(line['amount'])}")

    subtotal = sum(line["amount"] for line in invoice["lines"])
    if not close(subtotal, invoice["subtotal"]):
        problems.append(f"the lines add up to {money(subtotal)}, not the subtotal {money(invoice['subtotal'])}")
    tax_total = float(invoice["subtotal"]) + float(invoice["cgst"]) + float(invoice["sgst"])
    if not close(tax_total, invoice["total"]):
        problems.append(f"subtotal plus tax is {money(tax_total)}, not the total {money(invoice['total'])}")

    po_number = invoice.get("po_number")
    order = None
    if not po_number:
        problems.append("the invoice has no PO number")
    else:
        # The same MCP tool a model would call, called straight from Python
        reply = erp_tools["erp_get_purchase_order"].run({"po_number": po_number})
        if reply.startswith("{"):
            order = json.loads(reply)
        else:
            problems.append(reply)

    if order:
        if order["vendor"].lower() != str(invoice["vendor"]).lower():
            problems.append(f"the order is from {order['vendor']}, not {invoice['vendor']}")
        items = {item["item"]: item for item in order["lines"]}
        for line in invoice["lines"]:
            match = difflib.get_close_matches(line["description"], items, n=1, cutoff=0.6)
            if not match:
                problems.append(f"{line['description']} is not on {po_number}")
                continue
            ordered = items[match[0]]
            if not close(line["qty"], ordered["qty"]):
                problems.append(f"{line['description']}: billed {line['qty']:g}, ordered {ordered['qty']}")
            if not close(line["rate"], ordered["rate"]):
                problems.append(f"{line['description']}: billed at {money(line['rate'])}, "
                                f"ordered at {money(ordered['rate'])}")

    state["check"] = "INVALID" if problems else "VALID"
    state["problems"] = problems
    print(f"[check] {invoice.get('invoice_no')} against {po_number or 'no PO'}: {state['check']}")
    for problem in problems:
        print(f"  - {problem}")


def write_brief(state):
    invoice = state["invoice"]
    decision = "APPROVED for payment" if state["approved"] else "REJECTED"
    problems = "\n".join(f"- {p}" for p in state["problems"]) or "- none"
    state["brief"] = (f"Vendor: {invoice.get('vendor')}\n"
                      f"Invoice: {invoice.get('invoice_no')} for INR {money(invoice.get('total') or 0)}\n"
                      f"Decision: {decision}\n"
                      f"Problems found:\n{problems}\n"
                      f"Reviewer's note: {state.get('note') or 'none'}")


def record(state):
    invoice = state["invoice"]
    decision = "APPROVED" if state["approved"] else "REJECTED"
    print("[record]", erp_tools["erp_record_invoice"].run({
        "invoice": str(invoice.get("invoice_no")),
        "po_number": str(invoice.get("po_number") or ""),
        "vendor": str(invoice.get("vendor")),
        "total": float(invoice.get("total") or 0),
        "check": state["check"],
        "problems": "; ".join(state["problems"]),
        "decision": decision,
        "note": state.get("note") or "",
        "message": state["message"],
    }))
    state["result"] = decision


# a node that just runs a python function on the state
class Step(Node):
    def __init__(self, name, func, next=None):
        super().__init__(name, next)
        self.func = func

    def run(self, state):
        self.func(state)
        return state


nodes = {
    "start": StartNode("start", next="extractor"),
    "extractor": AgentNode("extractor", Extractor, input_key="input", output_key="invoice_data", next="check_fields"),
    "check_fields": DecisionNode("check_fields", all_fields_present),
    "check_order": Step("check_order", check_against_order, next="review"),
    # A person looks at the check before anything is written or sent
    "review": PauseNode("review", next="brief"),
    "brief": Step("brief", write_brief, next="writer"),
    "writer": AgentNode("writer", Writer, input_key="brief", output_key="message", next="record"),
    "record": Step("record", record),
}

memory = Memory.create()
spine = Spine(memory=memory, nodes=nodes, output_key="result")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Check an invoice against its purchase order.")
    parser.add_argument("invoice", nargs="?", help="the invoice number, e.g. ZP-26-0093")
    parser.add_argument("--resume", metavar="RUN_ID", help="continue a run that is waiting for review")
    parser.add_argument("--approve", action="store_true")
    parser.add_argument("--reject", action="store_true")
    parser.add_argument("--note", default="")
    args = parser.parse_args()

    if args.resume:
        if args.approve == args.reject:
            parser.error("pass --approve or --reject with --resume")
        result = spine.resume(args.resume, updates={"approved": args.approve, "note": args.note})
    elif args.invoice:
        result = spine.run(f"Check and validate the invoice with the number {args.invoice}")
    else:
        parser.error("give an invoice number, or --resume RUN_ID")

    if isinstance(result, Paused):
        print(f"\nWaiting for review. Run id: {result.run_id}")
        print(f"  approve: python -m trial-case.invoice-processing --resume {result.run_id} --approve --note \"...\"")
        print(f"  reject:  python -m trial-case.invoice-processing --resume {result.run_id} --reject --note \"...\"")
    else:
        print(f"\nDone: {result}")
