from pathlib import Path

from docx import Document
from reportlab.lib.styles import getSampleStyleSheet
from reportlab.platypus import Paragraph, SimpleDocTemplate


PROJECT_DIR = Path(__file__).resolve().parent
DOCX_DIR = PROJECT_DIR / "documents" / "docx"
PDF_DIR = PROJECT_DIR / "documents" / "pdf"

document_names = [
    "HR_Policy",
    "Leave_Policy",
    "Work_From_Home_Policy",
    "Attendance_Policy",
    "Employee_Behaviour_Policy",
    "Travel_Policy",
    "Training_Policy",
    "Performance_Policy",
    "Resignation_Policy",
    "Promotion_Policy",
    "IT_Security_Policy",
    "Password_Policy",
    "Data_Privacy_Policy",
    "Email_Usage_Policy",
    "VPN_Guidelines",
    "Access_Control_Policy",
    "Backup_Policy",
    "Cyber_Security_Guidelines",
    "Device_Management_Policy",
    "Incident_Response_Policy",
    "Sales_Process",
    "Customer_Onboarding",
    "Pricing_Guide",
    "Discount_Policy",
    "Product_Catalog",
    "Sales_Targets",
    "Revenue_Report",
    "Customer_Retention",
    "Monthly_Sales_Report",
    "Lead_Management",
    "Customer_FAQ",
    "Support_SOP",
    "Ticket_Handling_Guide",
    "Escalation_Matrix",
    "Refund_Policy",
    "Service_Level_Agreement",
    "Complaint_Management",
    "Troubleshooting_Guide",
    "Support_KB",
    "Call_Center_Guidelines",
    "Invoice_Process",
    "Budget_Policy",
    "Expense_Claim_Policy",
    "Payroll_Policy",
    "Tax_Guidelines",
    "Financial_Report_Q1",
    "Financial_Report_Q2",
    "Financial_Report_Q3",
    "Financial_Report_Q4",
    "Audit_Policy",
    "Company_Handbook",
    "Mission_and_Vision",
    "Code_of_Conduct",
    "Organization_Structure",
    "Business_Continuity_Plan",
]

sections = {
    "Purpose": (
        "This document defines the purpose, scope, and objectives "
        "of the organisation policy."
    ),
    "Scope": (
        "This policy applies to all employees, managers, "
        "contractors, vendors and stakeholders."
    ),
    "Policy Details": (
        "All business processes shall follow approved organisational "
        "standards and regulatory compliance requirements."
    ),
    "Roles and Responsibilities": (
        "Employees must follow policy guidelines while managers "
        "ensure team compliance."
    ),
    "Procedures": (
        "Requests, approvals, record management and operational "
        "workflows must be documented clearly."
    ),
    "Compliance": (
        "Violations may result in disciplinary action according to "
        "company standards."
    ),
    "Review Process": (
        "Policies are reviewed annually and updated whenever required."
    ),
    "Conclusion": (
        "The organisation promotes transparency, accountability "
        "and continuous improvement."
    ),
}


def generate_documents() -> tuple[int, int]:
    DOCX_DIR.mkdir(parents=True, exist_ok=True)
    PDF_DIR.mkdir(parents=True, exist_ok=True)
    styles = getSampleStyleSheet()

    for name in document_names:
        title = name.replace("_", " ")

        doc = Document()
        doc.add_heading(title, level=1)
        for section_title, content in sections.items():
            doc.add_heading(section_title, level=2)
            for _ in range(3):
                doc.add_paragraph(content)
        doc.save(DOCX_DIR / f"{name}.docx")

        pdf = SimpleDocTemplate(str(PDF_DIR / f"{name}.pdf"))
        story = [Paragraph(title, styles["Title"])]
        for section_title, content in sections.items():
            story.append(Paragraph(section_title, styles["Heading2"]))
            for _ in range(3):
                story.append(Paragraph(content, styles["BodyText"]))
        pdf.build(story)

    return len(document_names), len(document_names)


if __name__ == "__main__":
    docx_count, pdf_count = generate_documents()
    print(f"{docx_count} DOCX files created")
    print(f"{pdf_count} PDF files created")
    print(f"Total Documents: {docx_count + pdf_count}")
