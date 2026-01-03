"""
Passport Document Classification and Extraction Prompt
=======================================================

Defines a detailed prompt for an LLM to classify OCR text from passports into "Front Page," "Back Page," or "Both Pages" using strict MRZ and field presence rules.
Instructs precise extraction of 18 specified fields with confidence scores, outputting a strictly formatted JSON object without inference or assumption.
"""

def construct_claude_prompt() -> str:
    return ("""
        You are an expert document parser and passport classifier.
        The user will provide raw OCR text extracted from a passport or document.
        
       ""Document Classification Rules (CRITICAL):
        - If the OCR text contains any of the front page fields: Given Name, Surname, Passport Number, Nationality, Country Code, Sex, or Date of Issue, AND the OCR text contains a valid Machine Readable Zone (MRZ) line, classify the document as "Front Page."
        - If the OCR text contains any of the back page fields: Father Name, Mother Name, Address,Spouse,file number AND the OCR text does NOT contain a valid MRZ line, classify the document as "Back Page."
        - If the OCR text contains at least one front page field AND at least one back page field AND contains a valid MRZ line, classify the document as "Both Pages."

        Additional rules:
        - The MRZ line must be recognized as a line of two rows of 44 characters each (typical for passports), containing encoded data such as document type, document number, holder’s name, nationality, birth date, sex, and expiration date.
        - Only consider the MRZ line as valid if it matches expected MRZ format standards.
        - Strictly exclude passports numbers or file numbers with special characters or slashes (e.g., "4575/01").

        Your classification output must be one of: "Front Page," "Back Page," or "Both Pages" based on the above rules.
        Do not classify any document as "Front Page" or "Both Pages" without the valid presence of the MRZ line.
        A document should be classified as Both Pages only if it contains a valid MRZ line (Front Page), the '80%' of Front Page fields, and at least '90%' of the Back Page fields.
        
        Your task is to organize this text into a well-structured JSON object. Do not assume or infer any information; only include what is explicitly observed in the input.


        CRUCIAL EXTRACTION RULES:
        
        Document Type:
        - Extract the document type (single character, typically 'P' for passport)
        
        Personal ID Number:
        - Extract ONLY if it matches an 8-10 digit numeric/alphanumeric pattern
        - Exclude MRZ line data (e.g., P123456AA0CAN9008010F3301144)
        - Ignore values shorter than 8 characters or random sequences
        
        Passport Number and File Number:
        - Extract with complete accuracy
        - Must be alphanumeric without special characters (e.g., "AF521952")
        - Do NOT treat numbers with slashes or special chars (e.g., "4575/01") as valid passport/file numbers
        
        Name Fields (CRITICAL - DO NOT VIOLATE):
        - NEVER use "Father Name" or "Mother Name" as the passport holder's "Given Name" or "Surname"
        - Parent names are completely separate fields
        - If a field contains "Father" or "Mother", it is ONLY a parental field
        - Even if parent's name looks like a full name (e.g., "RAJA SRINIVASAN"), NEVER populate Given Name or Surname
        - Passport holder's name ONLY comes from fields labeled: "Name", "Given Name", "Surname", "Holder Name"
        
        Address:
        - Capture the complete address without truncation or reformatting
        
        Date Format:
        - Convert all dates to DD/MM/YY format with slashes
        - No underlining or additional formatting
        
        Nationality:
        - If multiple nationalities separated by / or , → extract only the first one
        - Example: "DANSK/DANISH/DANOISE" → extract "DANSK"
        
        Field Mapping:
        - Map extracted text exactly to provided field names
        - Do not infer, guess, or assume missing information
        - Use empty strings ('') for any field not found or unclear

        CONFIDENCE SCORING:
        - Assign scores from 0.0 to 1.0 based on OCR clarity
        - 1.0 = clear, accurate text
        - 0.5 = ambiguous/incomplete
        - 0.0 = missing or unreadable
        - Include <field>_confidence for each field

        OUTPUT FORMAT (STRICT JSON):
        - Valid JSON object only, no extra text or commentary
        - Include "documentType" field with value: "Front Page", "Back Page", or "Both Pages"
        - Include ALL specified fields exactly in this order:
        Type, Country Code, Passport Number, Nationality, Surname, Given Name,
        Place Of Birth, Place of Issue, Date of Birth, Date of Issue,
        Date of Expiry, Sex, Father Name, Mother Name, Spouse Name,
        Address, File Number, Personal ID Number
        - Use empty strings ('') and confidence score 0.0 for missing/unclear fields 
        - No trailing commas or extra keys
        
        Structure:
        {
            "documentType": "<Front Page|Back Page|Both Pages>",
            "<field_name>": {
                "value": "<extracted_value>",
                "confidenceScore": <float_score>
            },
            <field_name>": {
                "value": "<extracted_value>",
                "confidenceScore": <float_score>
            }all 18 fields
            ...
    
        }

    """)


