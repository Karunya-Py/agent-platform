# A small MCP server that stands in for the company's ERP. It has the purchase orders,
# the vendor contacts and the register where checked invoices get written.
# All the companies, people and emails in here are made up.

import csv
import datetime
import json
from pathlib import Path

from mcp.server.mcpserver import MCPServer

HERE = Path(__file__).parent
PURCHASE_ORDERS = HERE / "purchase-orders.json"
VENDORS = HERE / "vendors.json"
REGISTER = HERE / "invoice-register.csv"
COLUMNS = ["Invoice", "PO Number", "Vendor", "Total", "Check", "Problems",
           "Decision", "Reviewer Note", "Message To Vendor", "Date"]

server = MCPServer("erp")


@server.tool()
def get_purchase_order(po_number: str) -> str:
    """Get a purchase order by its number, as JSON with the vendor and the ordered lines."""
    orders = json.loads(PURCHASE_ORDERS.read_text())
    if po_number not in orders:
        return f"Purchase order {po_number} not found."
    return json.dumps(orders[po_number], indent=2)


@server.tool()
def get_vendor_contact(vendor: str) -> str:
    """Get the accounts contact (name and email) for a vendor."""
    vendors = json.loads(VENDORS.read_text())
    for name, contact in vendors.items():
        if name.lower() in vendor.lower() or vendor.lower() in name.lower():
            return json.dumps({"vendor": name, **contact})
    return f"No contact found for {vendor}."


@server.tool()
def record_invoice(invoice: str, po_number: str, vendor: str, total: float, check: str,
                   problems: str, decision: str, note: str, message: str) -> str:
    """Write a checked invoice to the invoice register."""
    new_file = not REGISTER.exists()
    with open(REGISTER, "a", newline="", encoding="utf-8") as f:
        writer = csv.writer(f)
        if new_file:
            writer.writerow(COLUMNS)
        writer.writerow([invoice, po_number, vendor, total, check, problems,
                         decision, note, message, datetime.date.today()])
    return f"Recorded {invoice} as {decision}."


if __name__ == "__main__":
    server.run()
