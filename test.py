import asyncio
import json
from datetime import datetime
import google.generativeai as genai
from gmail_tools import GmailReader, EmailClassifier, MetadataExtractor, SpamDetector # Add SpamDetector
from data_extraction_tool import (
    SpecificationParserTool,
    QuantityExtractorTool,
    MultiModelQuantityParserTool,
    CompanyInfoExtractorTool,
    PriceExtractorTool,
    LocationParserTool,
    DataNormalizerTool
) # Import all data extraction tools

# Configure Gemini API with the provided API key
genai.configure(api_key="AIzaSyDAfGuQGzef64xZP4YHJbRqDzD_dJqt7Lo")

async def main():
    all_email_results = [] # To store results for all emails
    output_lines_for_log = [] # To keep a separate log of operations

    # STEP 1: Read latest unread emails
    reader = GmailReader()
    emails_response = reader.execute(query="is:unread", max_results=5)
    
    output_lines_for_log.append("--- GMAIL READER RESULTS ---")
    if emails_response.get("status") == "success" and emails_response["data"]:
        output_lines_for_log.append(f"Status: {emails_response["status"]}")
        output_lines_for_log.append(f"Message: {emails_response["message"]}")
        output_lines_for_log.append(f"Found {len(emails_response["data"])} emails.")
        
        for i, email_data in enumerate(emails_response["data"]):
            current_email_output = {
                "timestamp": datetime.now().isoformat(),
                "email_subject": email_data.get("subject", ""),
                "email_sender": {
                    "name": "",
                    "email": ""
                },
                "classification": {
                    "type": "UNKNOWN",
                    "confidence": 0.0
                },
                "spam_info": {
                    "is_spam": False,
                    "spam_score": 0.0,
                    "reasons": []
                },
                "metadata": {
                    "urgency_score": 0.0,
                    "headers": {}
                },
                "extracted_products": []
            }

            output_lines_for_log.append(f"\nProcessing Email {i+1} (ID: {email_data.get("id")}, Subject: {email_data.get("subject", "")[:50]}...)")
            
            extracted_product = {
                "specifications": {
                    "product_type": "",
                    "brand": "",
                    "model": "",
                    "attributes": {}  
                },
                "quantity_info": {
                    "quantities": [],
                    "primary_quantity": 0
                },
                "multi_model_quantity": [],
                "company_info": {
                    "name": "",
                    "type": "",
                    "location": {"raw": "", "country": "", "country_code": "", "region": ""},
                    "emails": [],
                    "phones": []
                },
                "price_info": [],
                "location_info": [],
                "normalized_specifications": {
                    "ram": "",
                    "storage": "",
                    "screen_size": "",
                    "processor": ""
                }
            }
            
            email_subject = email_data.get("subject", "")
            email_content = email_data.get("body", "")
            email_sender_raw = email_data.get("sender", "")
            email_headers = email_data.get("headers", {})

            # --- METADATA EXTRACTION ---
            metadata_extractor = MetadataExtractor()
            metadata_result = metadata_extractor.execute(email_data=email_data)
            if metadata_result.get("status") == "success":
                current_email_output["timestamp"] = metadata_result["data"].get("timestamp", datetime.now()).isoformat()
                current_email_output["email_subject"] = metadata_result["data"].get("subject", email_subject)
                current_email_output["email_sender"]["name"] = metadata_result["data"].get("sender_name", "")
                current_email_output["email_sender"]["email"] = metadata_result["data"].get("sender_email", "")
                current_email_output["metadata"]["urgency_score"] = metadata_result["data"].get("urgency_score", 0.0)
                current_email_output["metadata"]["headers"] = email_headers # Directly use fetched headers
            else:
                output_lines_for_log.append(f"  Metadata extraction failed: {metadata_result.get("error", "Unknown error")}")
            
            # --- CLASSIFICATION ---
            classifier = EmailClassifier()
            classification_result = await classifier.execute(
                email_content=email_content,
                subject=email_subject,
                sender=email_sender_raw
            )
            if classification_result.get("status") == "success":
                current_email_output["classification"]["type"] = classification_result["data"]["classification"]
                current_email_output["classification"]["confidence"] = classification_result["data"]["confidence"]
                output_lines_for_log.append(f"  Classification: {classification_result["data"]["classification"]}")
            else:
                output_lines_for_log.append(f"  Classification failed: {classification_result.get("error", "Unknown error")}")

            # --- SPAM DETECTION ---
            spam_detector = SpamDetector()
            spam_result = await spam_detector.execute(
                email_content=email_content,
                subject=email_subject,
                sender=email_sender_raw,
                headers=email_headers
            )
            if spam_result.get("status") == "success":
                current_email_output["spam_info"]["is_spam"] = spam_result["data"]["is_spam"]
                current_email_output["spam_info"]["spam_score"] = spam_result["data"]["spam_score"]
                current_email_output["spam_info"]["reasons"] = spam_result["data"]["reasons"]
                output_lines_for_log.append(f"  Spam Detected: {spam_result["data"]["is_spam"]} (Score: {spam_result["data"]["spam_score"]:.2f})")
            else:
                output_lines_for_log.append(f"  Spam detection failed: {spam_result.get("error", "Unknown error")}")

            # --- SPECIFICATION EXTRACTION ---
            spec_parser = SpecificationParserTool()
            specs_result = await spec_parser.execute(text=email_content)
            if specs_result.get("status") == "success":
                extracted_specs = specs_result["data"].get("specifications", {})
                extracted_product["specifications"]["brand"] = extracted_specs.get("brand", [""])[0] if isinstance(extracted_specs.get("brand"), list) else extracted_specs.get("brand", "")
                extracted_product["specifications"]["model"] = extracted_specs.get("model", [""])[0] if isinstance(extracted_specs.get("model"), list) else extracted_specs.get("model", "")
                # Populate attributes
                for k, v in extracted_specs.items():
                    if k not in ["brand", "model", "processor", "ram", "storage", "screen"]:
                        extracted_product["specifications"]["attributes"][k] = v
                
                # Attempt to detect product type from subject/content
                if not extracted_product["specifications"]["product_type"]:
                    product_type_lower = email_subject.lower() + " " + email_content.lower()
                    if "laptop" in product_type_lower or "notebook" in product_type_lower:
                        extracted_product["specifications"]["product_type"] = "laptop"
                    elif "printer" in product_type_lower:
                        extracted_product["specifications"]["product_type"] = "printer"

            else:
                output_lines_for_log.append(f"  Specification extraction failed: {specs_result.get("error", "Unknown error")}")

            # --- QUANTITY EXTRACTION ---
            qty_extractor = QuantityExtractorTool()
            qty_result = await qty_extractor.execute(text=email_content)
            if qty_result.get("status") == "success":
                extracted_product["quantity_info"]["quantities"] = qty_result["data"].get("quantities", [])
                extracted_product["quantity_info"]["primary_quantity"] = qty_result["data"].get("primary_quantity", 0)
            else:
                output_lines_for_log.append(f"  Quantity extraction failed: {qty_result.get("error", "Unknown error")}")

            # --- MULTI-MODEL QUANTITY PARSER ---
            multi_model_parser = MultiModelQuantityParserTool()
            multi_model_result = await multi_model_parser.execute(text=email_content)
            if multi_model_result.get("status") == "success":
                extracted_product["multi_model_quantity"] = multi_model_result["data"].get("model_quantities", [])
            else:
                output_lines_for_log.append(f"  Multi-model quantity parsing failed: {multi_model_result.get("error", "Unknown error")}")

            # --- COMPANY INFO EXTRACTION ---
            company_extractor = CompanyInfoExtractorTool()
            company_result = await company_extractor.execute(text=email_content)
            if company_result.get("status") == "success":
                company_info = company_result["data"].get("company_info", {})
                extracted_product["company_info"]["name"] = company_info.get("name", "")
                extracted_product["company_info"]["type"] = company_info.get("type", "")
                if "location" in company_info:
                    extracted_product["company_info"]["location"] = {
                        "raw": company_info["location"].get("raw", ""),
                        "country": company_info["location"].get("country", ""),
                        "country_code": company_info["location"].get("country_code", ""),
                        "region": company_info["location"].get("region", "") # Added region
                    }
                extracted_product["company_info"]["emails"] = company_info.get("emails", [])
                extracted_product["company_info"]["phones"] = company_info.get("phones", [])
            else:
                output_lines_for_log.append(f"  Company info extraction failed: {company_result.get("error", "Unknown error")}")

            # --- PRICE EXTRACTION ---
            price_extractor = PriceExtractorTool()
            price_result = await price_extractor.execute(text=email_content)
            if price_result.get("status") == "success":
                extracted_product["price_info"] = price_result["data"].get("prices", [])
            else:
                output_lines_for_log.append(f"  Price extraction failed: {price_result.get("error", "Unknown error")}")

            # --- LOCATION PARSER ---
            location_parser = LocationParserTool()
            location_result = await location_parser.execute(text=email_content)
            if location_result.get("status") == "success":
                # Ensure location_info matches the structure, including 'standardized'
                extracted_product["location_info"] = [
                    {
                        "raw": loc.get("raw", ""),
                        "country": loc.get("country", ""),
                        "country_code": loc.get("country_code", ""),
                        "region": loc.get("region", ""),
                        "standardized": loc.get("standardized", False)
                    } for loc in location_result["data"].get("locations", [])
                ]
            else:
                output_lines_for_log.append(f"  Location parsing failed: {location_result.get("error", "Unknown error")}")

            # --- DATA NORMALIZER (for specifications) ---
            data_normalizer = DataNormalizerTool()
            # Use specifications extracted earlier for normalization
            specs_for_normalization = specs_result["data"].get("specifications", {}) if specs_result.get("status") == "success" else {}
            normalized_result = await data_normalizer.execute(specifications=specs_for_normalization, product_type=extracted_product["specifications"]["product_type"])
            if normalized_result.get("status") == "success":
                norm_specs = normalized_result["data"].get("normalized_specifications", {})
                extracted_product["normalized_specifications"]["ram"] = norm_specs.get("ram", "")
                extracted_product["normalized_specifications"]["storage"] = norm_specs.get("storage", "")
                extracted_product["normalized_specifications"]["screen_size"] = norm_specs.get("screen_size", "") # Changed from 'screen'
                extracted_product["normalized_specifications"]["processor"] = norm_specs.get("processor", "")
                # If processor is in attributes, move it to normalized
                if "processor" in extracted_product["specifications"]["attributes"] and not extracted_product["normalized_specifications"]["processor"]:
                    extracted_product["normalized_specifications"]["processor"] = extracted_product["specifications"]["attributes"].pop("processor")

            else:
                output_lines_for_log.append(f"  Data normalization failed: {normalized_result.get("error", "Unknown error")}")
            
            current_email_output["extracted_products"].append(extracted_product)
            all_email_results.append(current_email_output)

    else:
        output_lines_for_log.append(f"Status: {emails_response.get("status", "error")}")
        output_lines_for_log.append(f"Error: {emails_response.get("error", "Unknown error")}")
        output_lines_for_log.append(f"Message: {emails_response.get("message", "Failed to retrieve emails")}")

    # Save final JSON output to results.txt
    with open("results.txt", "w", encoding="utf-8") as f:
        json.dump(all_email_results, f, indent=2, ensure_ascii=False)
    
    # Also print the log lines to console
    for line in output_lines_for_log:
        print(line)
    print("\nFinal extracted data (JSON) saved to results.txt")

if __name__ == "__main__":
    asyncio.run(main())
