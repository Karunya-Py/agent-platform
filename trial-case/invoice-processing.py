from runtime.spine import Spine
from runtime.memory import Memory
from runtime.tools import Tool
from runtime.model import Model
from runtime.nodes import StartNode, LLMNode, ToolNode, AgentNode, DecisionNode
import pymupdf
import json
import os
import csv
import datetime

agent_directory = "trial-case/agents"
purchase_orders_file = "trial-case/purchase-orders.json"
output_file = "trial-case/validated-invoices.csv"
REQUIRED = ["vendor", "invoice_no", "date", "po_number",
            "lines", "subtotal", "cgst", "sgst", "total"]

# CSV format: PO Number, Invoice Text, date validated, validation status

with open(purchase_orders_file, "r") as f:
    purchase_orders = json.load(f)

def read_invoice(filepath):
   with pymupdf.open(filepath) as doc:
        return "\n".join(page.get_text() for page in doc)

def list_files_in_directory():
    return [os.path.join(agent_directory, f) for f in os.listdir(agent_directory)
            if os.path.isfile(os.path.join(agent_directory, f))]


def get_purchase_order_details(po_number):
    po_details = purchase_orders.get(po_number)
    if po_details:
        return json.dumps(po_details, indent=2)
    else:
        return f"Purchase order {po_number} not found."
    
def write_validated_invoice(po_number, invoice_text, validation_result):
    if not os.path.exists(output_file):
        with open(output_file, "w", newline="") as csvfile:
            writer = csv.writer(csvfile)
            writer.writerow(["PO Number", "Invoice Text", "Date Validated", "Validation Status"])
    
    with open(output_file, "a", newline="") as csvfile:
        writer = csv.writer(csvfile)
        writer.writerow([po_number, invoice_text, datetime.date.today(), validation_result])
        return "Row written to CSV."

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
get_po_details_tool = Tool(name="get_po_details",
                           func=get_purchase_order_details,
                            description="Fetches the details of a purchase order when given the PO number.",
                            schema={
                                "type": "object",
                                "properties": {
                                    "po_number": {"type": "string"}
                                },
                                "required": ["po_number"]
                            })
write_validated_invoice_tool = Tool(name="write_validated_invoice",
                                     func=write_validated_invoice,
                                        description="Writes the validated invoice details to a CSV file.",
                                        schema={
                                            "type": "object",
                                            "properties": {
                                                "po_number": {"type": "string"},
                                                "invoice_text": {"type": "string"},
                                                "validation_result": {"type": "string"}
                                            },
                                            "required": ["po_number", "invoice_text", "validation_result"]
                                        })

# Now we will create the model and the agents
model = Model("qwen3:4b")

Extractor = Spine(model=model, tools=[read_invoice_tool, list_files_tool],
                  system="You are an invoice extractor. Your task is to extract the text from a PDF invoice file. "
                         "You can use the 'list_files' tool to find the exact file path of the invoice PDF, "
                         "and then use the 'read_invoice' tool to read the text from that PDF file. "
                         "After reading it, reply with ONLY a JSON object and no other text, with these keys: "
                         + ", ".join(REQUIRED) + ". "
                         "'lines' is a list of objects with description, qty, rate and amount. "
                         "Numbers must be plain numbers with no commas or currency. "
                         "If a value is not on the invoice, use null. Never guess.")

Validator = Spine(model=model, tools=[get_po_details_tool, write_validated_invoice_tool],
                  system="You are an invoice validator. Your task is to validate the extracted invoice details against the purchase order information. "
                         "You can use the 'get_po_details' tool to fetch the purchase order details, "
                         "and then use the 'write_validated_invoice' tool to write the validated invoice details to a CSV file. "
                         "Set validation_result to exactly 'INVALID' or 'VALID'",)

def all_fields_present(state):
    # The extractor's reply is text, so pull out the JSON object before checking fields.
    reply = state.get("invoice_data") or ""
    start, end = reply.find("{"), reply.rfind("}")
    try:
        invoice_data = json.loads(reply[start:end + 1]) if start != -1 and end != -1 else {}
    except json.JSONDecodeError:
        invoice_data = {}
    if not isinstance(invoice_data, dict):
        invoice_data = {}

    missing_fields = [field for field in REQUIRED if invoice_data.get(field) in (None, "", [])]
    if missing_fields:
        state["retries"] = state.get("retries", 0) + 1
        if state["retries"] > 2:
            print(f"[decision] Giving up, still missing: {missing_fields}")
            state["validation_result"] = f"Needs review: missing {', '.join(missing_fields)}"
            return None
        print(f"[decision] Missing fields: {missing_fields}")
        return "extractor"
    else:
        print("[decision] All required fields are present.")
        return "validator"

nodes = {
    "start": StartNode("start", next="extractor"),
    "extractor": AgentNode("extractor", Extractor, input_key="input", output_key="invoice_data", next="check_fields"),
    "check_fields": DecisionNode("check_fields", all_fields_present),
    "validator": AgentNode("validator", Validator, input_key="invoice_data", output_key="validation_result", next=None),
}


memory = Memory.create()
spine = Spine(memory=memory, nodes=nodes, output_key="validation_result")
print(spine.run("Check and validate the invoice with the number ZP-26-0093"))
