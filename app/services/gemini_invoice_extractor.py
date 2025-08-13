import os
import json
import logging
import re
from typing import List, Dict
from langchain.schema import HumanMessage
from app.models.invoice_schema import  PageTextData, ElaboratedPageTextData
import pandas as pd

# Setup logging
logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(message)s",
    handlers=[logging.StreamHandler()]
)

class GeminiInvoiceExtractor:
    """
    A class to handle invoice page elaboration, mapping, and saving to YAML format.
    """

    def __init__(self, llm, output_path: str = './output/'):
        """
        Initialize the processor.

        :param llm: Language model used for text elaboration and invoice mapping.
        :param output_path: Directory path to save output files.
        """
        self.llm = llm
        self.output_path = output_path
        os.makedirs(self.output_path, exist_ok=True)


    def generate_elaborated_texts(self, pages: List[PageTextData]) -> List[ElaboratedPageTextData]:
        """
        Generate elaborated descriptions for each OCR page using LLM.

        :param pages: List of PageTextData.
        :return: List of ElaboratedPageTextData.
        """
        elaborated_pages = []
        # Limit to first 5 pages for testing
        pages = pages[:5]

        for page in pages:
            try:
                prompt = (
                    "You are an expert in reading semi-structured invoices.\n"
                    "Below is the raw OCR text from one page of a PDF invoice.\n"
                    "Write a clear and complete elaboration of what this invoice page contains in natural language.\n\n"
                    f"Page {page.page_number}:\n{page.text}"
                )
                response = self.llm.invoke([HumanMessage(content=prompt)])

                elaborated = ElaboratedPageTextData(
                    page_number=page.page_number,
                    filename=page.filename,
                    text=page.text,
                    elaborated_text=response.content.strip()
                )
                elaborated_pages.append(elaborated)
                logging.info(f"Elaborated page {page.page_number}")
            except Exception as e:
                logging.error(f"Error elaborating page {page.page_number}: {e}")

        return elaborated_pages

    def map_invoice_pages(self, elaborated_pages: List[ElaboratedPageTextData]) -> Dict[str, List[int]]:
        """
        Map each invoice number to the list of pages that belong to it.

        :param elaborated_pages: List of elaborated page data.
        :return: Dictionary mapping invoice number to list of page numbers.
        """
        # Prepare LLM input by formatting all pages
        formatted = "\n\n".join([f"Page {i+1}:\n{txt}" for i, txt in enumerate(elaborated_pages)])

        system_prompt = (
            "You are an expert in extracting structured business data from semi-structured commercial documents such as invoices and packing lists.\n\n"
            "You will be given OCR text from one or more pages of a PDF invoice or packing list.\n"
            "Your task is to carefully read the text, identify key invoice data points, and return ONLY a valid JSON object following this exact schema:\n\n"
            "{\n"
            '  "invoice_number": string,\n'
            '  "invoice_date": string (YYYY-MM-DD or null),\n'
            '  "invoice_due_date": string (YYYY-MM-DD or null),\n'
            '  "export_import_type": string,\n'
            '  "seller_name": string,\n'
            '  "seller_address": string,\n'
            '  "buyer_address": string,\n'
            '  "customer_po_number": string,\n'
            '  "customer_po_date": string (YYYY-MM-DD or null),\n'
            '  "payment_terms": string,\n'
            '  "delivery_terms": string,\n'
            '  "port_of_loading": string,\n'
            '  "port_of_discharge": string,\n'
            '  "hsn_code": string,\n'
            '  "currency": string,\n'
            '  "exchange_rate": number,\n'
            '  "total_tax_value": number,\n'
            '  "total_invoice_value": number,\n'
            '  "item_list": [\n'
            "    {\n"
            '      "description": string,\n'
            '      "qty": number,\n'
            '      "unit_price": number,\n'      
            '      "amount_incl_gst": number\n'
            "    }\n"
            "  ],\n"
            '  "total_net_weight_kg": number,\n'
            '  "total_gross_weight_kg": number,\n'
            '  "packing_details": string,\n'
            '  "bank_name": string,\n'
            '  "bank_account_number": string,\n'
            '  "bank_ifsc_code": string,\n'
            '  "bank_swift_code": string\n'
            "}\n\n"
            "Rules:\n"
            "- If a field is not found, return null for numbers or an empty string \"\" for text.\n"
            "- For dates, use ISO format YYYY-MM-DD when possible, else return null.\n"
            "- Page numbers must be integers ONLY (no strings, no words, no prefixes)"
            "- Return only valid JSON that is syntactically valid and contains ALL keys above.\n"
            "- Do not add explanations, comments, or text outside the JSON.\n"
            )


        user_prompt = (
        "Here are the elaborated texts for all pages:\n\n"
        f"{formatted}\n\n"
        "Now identify and group the pages by invoice number."
        )

        response = self.llm.invoke([
            HumanMessage(content=system_prompt),
            HumanMessage(content=user_prompt)
        ])

        # Parse and return the JSON result
        try:
            raw_content = response.content.strip()
            clean_response = self.clean_llm_json(raw_content)

            if not clean_response.startswith("{") or not clean_response.endswith("}"):
                logging.error(f"Invalid JSON format returned:\n{raw_content}")
                return {}

            try:
                invoice_map = json.loads(clean_response)
                logging.info(f"Mapped invoices: {invoice_map}")
                return invoice_map
            except json.JSONDecodeError as e:
                logging.error(f"JSON decoding failed: {e}\nRaw output:\n{raw_content}")
                return {}

        except Exception as e:
            logging.error(f"Error mapping invoice pages: {e}")
            return {}


    def clean_llm_json(self, text: str) -> str:
        """
        Cleans the LLM response to extract only the JSON content.

        :param text: Raw LLM output, possibly wrapped in ```json.
        :return: Cleaned JSON string.
        """
        try:
            match = re.search(r'({.*})', text, re.DOTALL)
            if text.startswith("```json"):
                text = text.replace("```json", "").strip()
            if text.startswith("```"):
                text = text.replace("```", "").strip()
            if text.endswith("```"):
                text = text[:-3].strip()
            return text
        except Exception as e:
            logging.error(f"Error cleaning LLM JSON: {text}")
            logging.warning(f"Could not clean LLM JSON properly: {e}")
            return text


    def extract_invoice_table_from_dict(self,invoices_dict: dict) -> list[dict]:
        """
        Extracts structured invoice data from a dictionary of {invoice_id: invoice_text}.

        This method:
        - Iterates over each invoice's full text (already merged from multiple pages)
        - Sends it to the LLM to extract all possible fields as JSON
        - Adds the `Invoice_ID` to each extracted JSON

        Parameters
        ----------
        invoices_dict : dict
            Dictionary where:
                - Key   = Invoice ID (string)
                - Value = Full invoice text (string)

        Returns
        -------
        list[dict]
            A list of extracted invoice dictionaries, each containing:
                - 'Invoice_ID': The invoice ID from the key
                - All extracted fields from the LLM
            Returns an empty list if no valid data is extracted.

        Exceptions
        ----------
        Logs errors but does not raise exceptions.
        """
        results = []

        try:
            if not invoices_dict or not isinstance(invoices_dict, dict):
                logging.warning("⚠ No valid invoice dictionary provided.")
                return []

            for invoice_id, invoice_text in invoices_dict.items():
                try:
                    prompt = ("You are an expert in extracting structured business data from semi-structured commercial documents such as invoices and packing lists.\n\n"
                        "You will be given OCR text from one or more pages of a PDF invoice or packing list.\n"
                        "Your task is to carefully read the text, identify key invoice data points, and return ONLY a valid JSON object following this exact schema:\n\n"
                        "{\n"
                        '  "invoice_number": string,\n'
                        '  "invoice_date": string (YYYY-MM-DD or null),\n'
                        '  "invoice_due_date": string (YYYY-MM-DD or null),\n'
                        '  "export_import_type": string,\n'
                        '  "seller_name": string,\n'
                        '  "seller_address": string,\n'
                        '  "buyer_address": string,\n'
                        '  "customer_po_number": string,\n'
                        '  "customer_po_date": string (YYYY-MM-DD or null),\n'
                        '  "payment_terms": string,\n'
                        '  "delivery_terms": string,\n'
                        '  "port_of_loading": string,\n'
                        '  "port_of_discharge": string,\n'
                        '  "hsn_code": string,\n'
                        '  "currency": string,\n'
                        '  "exchange_rate": number,\n'
                        '  "total_tax_value": number,\n'
                        '  "total_invoice_value": number,\n'
                        '  "item_list": [\n'
                        "    {\n"
                        '      "description": string,\n'
                        '      "qty": number,\n'
                        '      "unit_price": number,\n'      
                        '      "amount_incl_gst": number\n'
                        "    }\n"
                        "  ],\n"
                        '  "total_net_weight_kg": number,\n'
                        '  "total_gross_weight_kg": number,\n'
                        '  "packing_details": string,\n'
                        '  "bank_name": string,\n'
                        '  "bank_account_number": string,\n'
                        '  "bank_ifsc_code": string,\n'
                        '  "bank_swift_code": string\n'
                        "}\n\n"
                        "Rules:\n"
                        "- If a field is not found, return null for numbers or an empty string \"\" for text.\n"
                        "- For dates, use ISO format YYYY-MM-DD when possible, else return null.\n"
                        "- Page numbers must be integers ONLY (no strings, no words, no prefixes)"
                        "- Return only valid JSON that is syntactically valid and contains ALL keys above.\n"
                        "- Do not add explanations, comments, or text outside the JSON.\n"
                        )
                    

                    response = self.llm.invoke([HumanMessage(content=prompt)])
                    clean_json = self.clean_llm_json(response.content)
                    invoice_data = json.loads(clean_json)

                    if isinstance(invoice_data, dict):
                        invoice_data["Invoice_ID"] = invoice_id
                        results.append(invoice_data)
                    else:
                        logging.warning(f"⚠ LLM did not return a valid dict for invoice {invoice_id}")

                except json.JSONDecodeError as e:
                    logging.error(f"❌ JSON parsing failed for invoice {invoice_id}: {e}")
                except Exception as e:
                    logging.error(f"❌ Error processing invoice {invoice_id}: {e}")

            return results

        except Exception as e:
            logging.exception(f"Unexpected error in extract_invoice_table_from_dict: {e}")
            return []


    def combine_invoice_text(page_mapping: Dict[str, List[int]],
                             elaborated_text_pages: List[ElaboratedPageTextData]
        ) -> Dict[str, str]:
        """
        Combines elaborated text for each invoice based on a given page mapping.

        Args:
        page_mapping (Dict[str, List[int]]): Dictionary mapping invoice IDs to a list of page numbers.
        Example: {"INV001": [1, 2], "INV002": [3]}

        elaborated_text_pages (List[ElaboratedTextPageData]): List of ElaboratedTextPageData objects
        containing page numbers and text.

        Returns:
            Dict[str, str]: A dictionary mapping invoice IDs to concatenated elaborated text.
            Example: {"INV001": "Full text from page 1 and 2...", "INV002": "Text from page 3"}
        """
        try:
            # Convert list to dict for quick lookup
            page_text_lookup = {page.page_number: page.text for page in elaborated_text_pages}
            logging.info("Page text lookup table created with %d entries.", len(page_text_lookup))

            combined_texts = {}

            for invoice_id, pages in page_mapping.items():
                combined_text = []
                for page_num in pages:
                    text = page_text_lookup.get(page_num)
                    if text:
                        combined_text.append(text)
                    else:
                        logging.warning(
                            "Page number %d for invoice %s not found in provided elaborated text data.",
                            page_num, invoice_id
                        )
                combined_texts[invoice_id] = "\n".join(combined_text).strip()
                logging.info("Combined %d pages for invoice %s.", len(combined_text), invoice_id)

                return combined_texts

        except Exception as e:
            logging.exception("Error occurred while combining invoice texts: %s", e)
            raise
        

    def invoices_to_table(self, invoice_jsons):
        """
        Converts a list of invoice JSON objects into a two-column tabular format.

        This method iterates over each invoice's extracted key-value pairs and
        creates a DataFrame with:
        - Column 1: "Field Name"
        - Column 2: "Value"
        Four empty rows are inserted between invoices for visual separation.

        Parameters
        ----------
        invoice_jsons : list[dict]
            A list of dictionaries, where each dictionary contains key-value pairs
            representing an invoice's extracted fields.

        Returns
        -------
        pd.DataFrame
            A Pandas DataFrame containing all invoices in the desired format.
            Returns an empty DataFrame if no valid data is provided.

        Exceptions
        ----------
        Logs errors but does not raise exceptions.
        """
        try:
            if not invoice_jsons or not isinstance(invoice_jsons, list):
                logging.warning("⚠ No invoice data provided to convert to table.")
                return pd.DataFrame(columns=["Field Name", "Value"])

            rows = []
            for invoice in invoice_jsons:
                if not isinstance(invoice, dict):
                    logging.warning(f"⚠ Skipping invalid invoice data: {invoice}")
                    continue

                for field, value in invoice.items():
                    rows.append({"Field Name": field, "Value": value})

                # Add 4 blank rows between invoices
                rows.extend([{"Field Name": "", "Value": ""} for _ in range(4)])

            return pd.DataFrame(rows)

        except Exception as e:
            logging.error(f"❌ Error creating invoice table: {e}")
            return pd.DataFrame(columns=["Field Name", "Value"])


    def ocr_to_yaml_text(self, pages: List[PageTextData]):
        """
        Processes a list of PageTextData objects to:
      1. Generate elaborated text from OCR pages.
      2. Map each invoice to its corresponding page indices.
      3. Save each invoice's content as a YAML-formatted .txt file.

        Args:
        pages (List[PageTextData]): List of OCR-processed page text objects.

        Returns:
        List[str]: List of output file paths.

        Raises:
        Exception: Logs and raises any unexpected exceptions during the processing.
        """
        output_files = []
        try:
            # Step 1: Generate elaborated text from OCR
            elaborative_pages = self.generate_elaborated_texts(pages)

            # Step 2: Map invoice numbers to page indices
            mapped_invoice = self.map_invoice_pages(elaborative_pages)
            logging.info(f"Mapped pages: {mapped_invoice}")

        # Step 3: Save as JSON if valid
            if isinstance(mapped_invoice, dict) and mapped_invoice.get("invoice_number"):
                self.save_invoice_json(mapped_invoice)
                file_path = os.path.join(self.output_path, f"{mapped_invoice['invoice_number']}.json")
                output_files.append(file_path)

            return output_files
        except Exception as e:
            print(f"❌ Error in ocr_to_yaml_text: {e}")
            raise

    def save_invoice_json(self, invoice_data: dict):
        """
        Save a single extracted invoice dictionary to a JSON file named <invoice_number>.json.
        """
        try:
            invoice_number = invoice_data.get("invoice_number") or invoice_data.get("Invoice_ID")
            if not invoice_number:
                logging.warning("No invoice_number found in invoice data, skipping save.")
                return
            #If Invoice number contains a /
            invoice_number = str(invoice_number).replace("/", "_")
            file_path = os.path.join(self.output_path, f"{invoice_number}.json")
            with open(file_path, "w", encoding="utf-8") as f:
                json.dump(invoice_data, f, indent=2, ensure_ascii=False)
            logging.info(f"✅ JSON saved for {invoice_number} at {file_path}")
        except Exception as e:
            logging.error(f"Failed to save invoice JSON: {e}")


