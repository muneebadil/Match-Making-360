"""
Data Extraction Tools for B2B Marketplace Matchmaking

This module provides specialized tools for extracting structured data from email content:
- Specification parser for product specifications
- Quantity extractor for various quantity formats
- Multi-model quantity parser for complex listings
- Company information extractor
- Price extractor for multiple currencies
- Location parser for geographic standardization
- Data normalizer for specification standardization
"""
import re
import json
import logging
from typing import Dict, List, Any, Optional, Union, Tuple
from pydantic import BaseModel, Field
from decimal import Decimal
import asyncio
import google.generativeai as genai

from base_tool import BaseTool

logger = logging.getLogger(__name__)


class SpecificationParserInput(BaseModel):
    """Input schema for specification parser"""
    text: str = Field(..., description="Text content to parse for product specifications")
    product_type: Optional[str] = Field(None, description="Expected product type (e.g., 'laptop', 'printer')")


class QuantityExtractorInput(BaseModel):
    """Input schema for quantity extractor"""
    text: str = Field(..., description="Text content to extract quantities from")


class MultiModelQuantityParserInput(BaseModel):
    """Input schema for multi-model quantity parser"""
    text: str = Field(..., description="Text content with multiple model-quantity pairs")


class CompanyInfoExtractorInput(BaseModel):
    """Input schema for company information extractor"""
    text: str = Field(..., description="Text content to extract company information from")


class PriceExtractorInput(BaseModel):
    """Input schema for price extractor"""
    text: str = Field(..., description="Text content to extract price information from")


class LocationParserInput(BaseModel):
    """Input schema for location parser"""
    text: str = Field(..., description="Text content to extract and standardize location information")


class DataNormalizerInput(BaseModel):
    """Input schema for data normalizer"""
    specifications: Dict[str, Any] = Field(..., description="Raw specifications to normalize")
    product_type: Optional[str] = Field(None, description="Product type for context-specific normalization")


class SpecificationParserTool(BaseTool):
    """Tool for parsing product specifications using NLP and LLM capabilities"""
    
    name: str = "specification_parser"
    description: str = "Extract structured product specifications from text using NLP and LLM analysis"
    args_schema = SpecificationParserInput
    
    def __init__(self, **kwargs):
        super().__init__(**kwargs)
        self.spec_patterns = {
            'laptop': {
                'brand': r'\b(Dell|HP|Lenovo|Asus|Acer|Apple|MSI|Razer|Alienware)\b',
                'model': r'\b([A-Z0-9]{4,8})\b',
                'processor': r'\b(i[3579]|Core|AMD|Ryzen|Intel)\b.*?\b(\d+(?:\.\d+)?GHz)?\b',
                'ram': r'\b(\d+)\s*GB\s*(RAM|Memory|DDR[34]?)\b',
                'storage': r'\b(\d+)\s*(GB|TB)\s*(SSD|HDD|Storage)\b',
                'screen': r'\b(\d+(?:\.\d+)?)\s*["\']?\s*(inch|in)\b'
            },
            'printer': {
                'brand': r'\b(Canon|HP|Epson|Brother|Xerox|Lexmark)\b',
                'model': r'\b([A-Z0-9]{4,12})\b',
                'type': r'\b(Inkjet|Laser|Thermal|Dot Matrix|3D)\b',
                'color': r'\b(Color|Colour|Monochrome|Black and White|B&W)\b',
                'paper_size': r'\b(A[0-6]|Letter|Legal|Tabloid)\b',
                'connectivity': r'\b(WiFi|Ethernet|USB|Bluetooth|Wireless)\b'
            }
        }
    
    async def execute(self, text: str, product_type: Optional[str] = None, **kwargs) -> Dict[str, Any]:
        """Extract product specifications from text"""
        try:
            self.log_usage("specification_parsing", success=True, text_length=len(text))
            
            # First, try pattern-based extraction
            pattern_specs = self._extract_with_patterns(text, product_type)
            
            # Then enhance with LLM analysis
            llm_specs = await self._extract_with_llm(text, product_type, pattern_specs)
            
            # Combine and validate results
            final_specs = self._merge_specifications(pattern_specs, llm_specs)
            
            return self.format_success_response({
                'specifications': final_specs,
                'confidence_score': self._calculate_confidence(final_specs),
                'extraction_method': 'hybrid_pattern_llm'
            })
            
        except Exception as e:
            self.log_usage("specification_parsing", success=False, error=str(e))
            return self.handle_error(e, "Failed to parse specifications")
    
    def _extract_with_patterns(self, text: str, product_type: Optional[str]) -> Dict[str, Any]:
        """Extract specifications using regex patterns"""
        specs = {}
        
        # Determine product type if not provided
        if not product_type:
            product_type = self._detect_product_type(text)
        
        patterns = self.spec_patterns.get(product_type, {})
        
        for spec_name, pattern in patterns.items():
            matches = re.findall(pattern, text, re.IGNORECASE)
            if matches:
                if spec_name in ['ram', 'storage']:
                    # Extract numeric values
                    specs[spec_name] = [match[0] if isinstance(match, tuple) else match for match in matches]
                else:
                    specs[spec_name] = matches
        
        return specs
    
    async def _extract_with_llm(self, text: str, product_type: Optional[str], pattern_specs: Dict[str, Any]) -> Dict[str, Any]:
        """Extract specifications using LLM analysis"""
        prompt = f"""
        Extract detailed product specifications from the following text. Focus on technical specifications, model numbers, and key features.
        
        Product Type: {product_type or 'Unknown'}
        Existing Pattern Matches: {json.dumps(pattern_specs, indent=2)}
        
        Text to analyze:
        {text}
        
        Please extract and return a JSON object with the following structure:
        {{
            "brand": "manufacturer name",
            "model": "model number/name",
            "specifications": {{
                "key1": "value1",
                "key2": "value2"
            }},
            "features": ["feature1", "feature2"],
            "technical_details": {{
                "detail1": "value1"
            }}
        }}
        
        Focus on accuracy and only include information that is clearly stated in the text.
        """
        
        try:
            # response = await self.llm_manager.call_llm(
            #     task_type="data_extraction",
            #     prompt=prompt,
            #     max_tokens=1000,
            #     temperature=0.1
            # )
            
            gemini_response = genai.GenerativeModel("models/gemini-flash-latest").generate_content(prompt)
            response_content = gemini_response.text

            # if response.success:
                # Parse JSON response
            try:
                llm_specs = json.loads(response_content)
                return llm_specs
            except json.JSONDecodeError:
                # Try to extract JSON from response
                json_match = re.search(r'\{.*\}', response_content, re.DOTALL)
                if json_match:
                    return json.loads(json_match.group())
            
        except Exception as e:
            logger.warning(f"LLM specification extraction failed: {e}")
        
        return {}
    
    def _detect_product_type(self, text: str) -> str:
        """Detect product type from text"""
        text_lower = text.lower()
        
        laptop_keywords = ['laptop', 'notebook', 'dell', 'hp pavilion', 'thinkpad', 'macbook']
        printer_keywords = ['printer', 'inkjet', 'laser', 'canon', 'epson', 'print']
        
        laptop_score = sum(1 for keyword in laptop_keywords if keyword in text_lower)
        printer_score = sum(1 for keyword in printer_keywords if keyword in text_lower)
        
        if laptop_score > printer_score:
            return 'laptop'
        elif printer_score > laptop_score:
            return 'printer'
        else:
            return 'unknown'
    
    def _merge_specifications(self, pattern_specs: Dict[str, Any], llm_specs: Dict[str, Any]) -> Dict[str, Any]:
        """Merge pattern-based and LLM-based specifications"""
        merged = {}
        
        # Start with pattern specs
        merged.update(pattern_specs)
        
        # Add LLM specs, giving preference to pattern specs for conflicts
        for key, value in llm_specs.items():
            if key not in merged or not merged[key]:
                merged[key] = value
        
        return merged
    
    def _calculate_confidence(self, specs: Dict[str, Any]) -> float:
        """Calculate confidence score based on extracted specifications"""
        if not specs:
            return 0.0
        
        # Base confidence on number and quality of extracted specs
        essential_fields = ['brand', 'model']
        optional_fields = ['specifications', 'features', 'technical_details']
        
        score = 0.0
        for field in essential_fields:
            if field in specs and specs[field]:
                score += 0.4
        
        for field in optional_fields:
            if field in specs and specs[field]:
                score += 0.1
        
        return min(score, 1.0)


class QuantityExtractorTool(BaseTool):
    """Tool for extracting and normalizing quantity information from various formats"""
    
    name: str = "quantity_extractor"
    description: str = "Extract and normalize quantity information from text in various formats"
    args_schema = QuantityExtractorInput
    
    def __init__(self, **kwargs):
        super().__init__(**kwargs)
        self.quantity_patterns = [
            r'(\d+)\s*(?:x|units?|pcs?|pieces?)\b',  # "5 units", "326x", "10 pcs"
            r'\b(\d+)\s*(?:units?|pcs?|pieces?)\b',  # "105 units"
            r'\b(one|two|three|four|five|six|seven|eight|nine|ten|eleven|twelve|thirteen|fourteen|fifteen|sixteen|seventeen|eighteen|nineteen|twenty)\b',  # Written numbers
            r'\b(\d+)\b(?!\s*(?:GB|TB|MHz|GHz|inch|mm|cm))',  # Standalone numbers (not specs)
        ]
        
        self.word_to_number = {
            'one': 1, 'two': 2, 'three': 3, 'four': 4, 'five': 5,
            'six': 6, 'seven': 7, 'eight': 8, 'nine': 9, 'ten': 10,
            'eleven': 11, 'twelve': 12, 'thirteen': 13, 'fourteen': 14, 'fifteen': 15,
            'sixteen': 16, 'seventeen': 17, 'eighteen': 18, 'nineteen': 19, 'twenty': 20
        }
    
    async def execute(self, text: str, **kwargs) -> Dict[str, Any]:
        """Extract quantity information from text"""
        try:
            self.log_usage("quantity_extraction", success=True, text_length=len(text))
            
            quantities = []
            
            # Extract using patterns
            for pattern in self.quantity_patterns:
                matches = re.findall(pattern, text, re.IGNORECASE)
                for match in matches:
                    if match.isdigit():
                        quantities.append(int(match))
                    elif match.lower() in self.word_to_number:
                        quantities.append(self.word_to_number[match.lower()])
            
            # Remove duplicates and sort
            quantities = sorted(list(set(quantities)))
            
            # Determine most likely quantity
            primary_quantity = self._determine_primary_quantity(quantities, text)
            
            return self.format_success_response({
                'quantities': quantities,
                'primary_quantity': primary_quantity,
                'total_found': len(quantities)
            })
            
        except Exception as e:
            self.log_usage("quantity_extraction", success=False, error=str(e))
            return self.handle_error(e, "Failed to extract quantities")
    
    def _determine_primary_quantity(self, quantities: List[int], text: str) -> Optional[int]:
        """Determine the most likely primary quantity from extracted values"""
        if not quantities:
            return None
        
        if len(quantities) == 1:
            return quantities[0]
        
        # Look for context clues
        text_lower = text.lower()
        
        # Check for "want to buy/sell X units" patterns
        for qty in quantities:
            if f"{qty} units" in text_lower or f"{qty}x" in text_lower:
                return qty
        
        # Return the largest reasonable quantity (likely the main quantity)
        reasonable_quantities = [q for q in quantities if 1 <= q <= 10000]
        return max(reasonable_quantities) if reasonable_quantities else quantities[0]


class MultiModelQuantityParserTool(BaseTool):
    """Tool for parsing complex listings with multiple model-quantity pairs"""
    
    name: str = "multi_model_quantity_parser"
    description: str = "Parse complex listings with multiple model-quantity pairs (e.g., '5400 – 105 units, 7480 – 80 units')"
    args_schema = MultiModelQuantityParserInput
    
    def __init__(self, **kwargs):
        super().__init__(**kwargs)
        self.model_quantity_patterns = [
            r'(\w+)\s*[-–—]\s*(\d+)\s*(?:units?|pcs?|pieces?)?',  # "5400 – 105 units"
            r'(\w+):\s*(\d+)',  # "5400: 105"
            r'(\w+)\s*\(\s*(\d+)\s*\)',  # "5400 (105)"
            r'(\w+)\s*x\s*(\d+)',  # "5400 x 105"
        ]
    
    async def execute(self, text: str, **kwargs) -> Dict[str, Any]:
        """Parse multiple model-quantity pairs from text"""
        try:
            self.log_usage("multi_model_parsing", success=True, text_length=len(text))
            
            model_quantities = []
            
            # Extract model-quantity pairs using patterns
            for pattern in self.model_quantity_patterns:
                matches = re.findall(pattern, text, re.IGNORECASE)
                for model, quantity in matches:
                    try:
                        qty_int = int(quantity)
                        model_quantities.append({
                            'model': model.strip(),
                            'quantity': qty_int
                        })
                    except ValueError:
                        continue
            
            # Remove duplicates based on model
            seen_models = set()
            unique_pairs = []
            for pair in model_quantities:
                if pair['model'] not in seen_models:
                    unique_pairs.append(pair)
                    seen_models.add(pair['model'])
            
            # Calculate totals
            total_quantity = sum(pair['quantity'] for pair in unique_pairs)
            total_models = len(unique_pairs)
            
            return self.format_success_response({
                'model_quantities': unique_pairs,
                'total_quantity': total_quantity,
                'total_models': total_models,
                'parsing_success': len(unique_pairs) > 0
            })
            
        except Exception as e:
            self.log_usage("multi_model_parsing", success=False, error=str(e))
            return self.handle_error(e, "Failed to parse model-quantity pairs")


class CompanyInfoExtractorTool(BaseTool):
    """Tool for extracting supplier/buyer company information with location parsing"""
    
    name: str = "company_info_extractor"
    description: str = "Extract company information including name, location, and contact details"
    args_schema = CompanyInfoExtractorInput
    
    def __init__(self, **kwargs):
        super().__init__(**kwargs)
        self.company_patterns = {
            'company_name': r'(?:Supplier|Buyer|Company):\s*([A-Z][A-Z\s&.,()-]+?)(?:\s*\([^)]+\))?',
            'company_with_location': r'([A-Z][A-Z\s&.,()-]+?)\s*\(([^)]+)\)',
            'email': r'\b[A-Za-z0-9._%+-]+@[A-Za-z0-9.-]+\.[A-Z|a-z]{2,}\b',
            'phone': r'[\+]?[1-9]?[0-9]{7,15}',
        }
        
        self.country_codes = {
            'USA': 'United States',
            'US': 'United States',
            'Malaysia': 'Malaysia',
            'MY': 'Malaysia',
            'Singapore': 'Singapore',
            'SG': 'Singapore',
            'China': 'China',
            'CN': 'China',
            'India': 'India',
            'IN': 'India',
            'UK': 'United Kingdom',
            'Germany': 'Germany',
            'DE': 'Germany',
        }
    
    async def execute(self, text: str, **kwargs) -> Dict[str, Any]:
        """Extract company information from text"""
        try:
            self.log_usage("company_info_extraction", success=True, text_length=len(text))
            
            company_info = {}
            
            # Extract company name and location
            company_with_location = re.search(self.company_patterns['company_with_location'], text)
            if company_with_location:
                company_info['name'] = company_with_location.group(1).strip()
                location_raw = company_with_location.group(2).strip()
                company_info['location'] = self._standardize_location(location_raw)
            else:
                # Try to extract company name without location
                company_name = re.search(self.company_patterns['company_name'], text)
                if company_name:
                    company_info['name'] = company_name.group(1).strip()
            
            # Extract contact information
            emails = re.findall(self.company_patterns['email'], text)
            if emails:
                company_info['emails'] = emails
            
            phones = re.findall(self.company_patterns['phone'], text)
            if phones:
                company_info['phones'] = phones
            
            # Determine company type (buyer/seller)
            company_type = self._determine_company_type(text)
            if company_type:
                company_info['type'] = company_type
            
            return self.format_success_response({
                'company_info': company_info,
                'extraction_confidence': self._calculate_company_confidence(company_info)
            })
            
        except Exception as e:
            self.log_usage("company_info_extraction", success=False, error=str(e))
            return self.handle_error(e, "Failed to extract company information")
    
    def _standardize_location(self, location: str) -> Dict[str, str]:
        """Standardize location information"""
        location_clean = location.strip()
        
        # Check for known country codes/names
        for code, full_name in self.country_codes.items():
            if code.lower() in location_clean.lower():
                return {
                    'raw': location_clean,
                    'country': full_name,
                    'country_code': code if len(code) <= 3 else None
                }
        
        return {
            'raw': location_clean,
            'country': location_clean,
            'country_code': None
        }
    
    def _determine_company_type(self, text: str) -> Optional[str]:
        """Determine if company is buyer or seller"""
        text_lower = text.lower()
        
        sell_indicators = ['supplier', 'want to sell', 'wts', 'selling', 'offer']
        buy_indicators = ['buyer', 'want to buy', 'wtb', 'buying', 'looking for', 'need']
        
        sell_score = sum(1 for indicator in sell_indicators if indicator in text_lower)
        buy_score = sum(1 for indicator in buy_indicators if indicator in text_lower)
        
        if sell_score > buy_score:
            return 'seller'
        elif buy_score > sell_score:
            return 'buyer'
        else:
            return None
    
    def _calculate_company_confidence(self, company_info: Dict[str, Any]) -> float:
        """Calculate confidence score for extracted company information"""
        score = 0.0
        
        if 'name' in company_info:
            score += 0.4
        if 'location' in company_info:
            score += 0.3
        if 'emails' in company_info:
            score += 0.2
        if 'type' in company_info:
            score += 0.1
        
        return min(score, 1.0)


class PriceExtractorTool(BaseTool):
    """Tool for extracting price information in multiple currencies and formats"""
    
    name: str = "price_extractor"
    description: str = "Extract price information from text supporting multiple currencies and formats"
    args_schema = PriceExtractorInput
    
    def __init__(self, **kwargs):
        super().__init__(**kwargs)
        self.price_patterns = [
            r'\$\s*(\d+(?:,\d{3})*(?:\.\d{2})?)',  # $1,000.00
            r'(\d+(?:,\d{3})*(?:\.\d{2})?)\s*USD',  # 1000 USD
            r'(\d+(?:,\d{3})*(?:\.\d{2})?)\s*dollars?',  # 1000 dollars
            r'€\s*(\d+(?:,\d{3})*(?:\.\d{2})?)',  # €1,000.00
            r'(\d+(?:,\d{3})*(?:\.\d{2})?)\s*EUR',  # 1000 EUR
            r'£\s*(\d+(?:,\d{3})*(?:\.\d{2})?)',  # £1,000.00
            r'(\d+(?:,\d{3})*(?:\.\d{2})?)\s*GBP',  # 1000 GBP
            r'¥\s*(\d+(?:,\d{3})*(?:\.\d{2})?)',  # ¥1,000.00
            r'(\d+(?:,\d{3})*(?:\.\d{2})?)\s*(?:JPY|CNY)',  # 1000 JPY
            r'RM\s*(\d+(?:,\d{3})*(?:\.\d{2})?)',  # RM1,000.00 (Malaysian Ringgit)
        ]
        
        self.currency_symbols = {
            '$': 'USD',
            '€': 'EUR',
            '£': 'GBP',
            '¥': 'JPY',
            'RM': 'MYR'
        }
    
    async def execute(self, text: str, **kwargs) -> Dict[str, Any]:
        """Extract price information from text"""
        try:
            self.log_usage("price_extraction", success=True, text_length=len(text))
            
            prices = []
            
            # Extract prices using patterns
            for pattern in self.price_patterns:
                matches = re.findall(pattern, text, re.IGNORECASE)
                for match in matches:
                    try:
                        # Clean and convert price
                        price_str = match.replace(',', '')
                        price_value = float(price_str)
                        
                        # Determine currency
                        currency = self._determine_currency(pattern, text, match)
                        
                        prices.append({
                            'value': price_value,
                            'currency': currency,
                            'raw_text': match,
                            'formatted': self._format_price(price_value, currency)
                        })
                    except ValueError:
                        continue
            
            # Remove duplicates and sort by value
            unique_prices = self._deduplicate_prices(prices)
            unique_prices.sort(key=lambda x: x['value'])
            
            # Determine price range
            price_range = self._determine_price_range(unique_prices)
            
            return self.format_success_response({
                'prices': unique_prices,
                'price_range': price_range,
                'total_found': len(unique_prices)
            })
            
        except Exception as e:
            self.log_usage("price_extraction", success=False, error=str(e))
            return self.handle_error(e, "Failed to extract prices")
    
    def _determine_currency(self, pattern: str, text: str, match: str) -> str:
        """Determine currency from pattern and context"""
        if '$' in pattern:
            return 'USD'
        elif '€' in pattern:
            return 'EUR'
        elif '£' in pattern:
            return 'GBP'
        elif '¥' in pattern:
            return 'JPY'
        elif 'RM' in pattern:
            return 'MYR'
        elif 'USD' in pattern:
            return 'USD'
        elif 'EUR' in pattern:
            return 'EUR'
        elif 'GBP' in pattern:
            return 'GBP'
        elif 'JPY' in pattern or 'CNY' in pattern:
            return 'JPY'
        else:
            return 'USD'  # Default to USD
    
    def _format_price(self, value: float, currency: str) -> str:
        """Format price with currency symbol"""
        if currency == 'USD':
            return f"${value:,.2f}"
        elif currency == 'EUR':
            return f"€{value:,.2f}"
        elif currency == 'GBP':
            return f"£{value:,.2f}"
        elif currency == 'JPY':
            return f"¥{value:,.0f}"
        elif currency == 'MYR':
            return f"RM{value:,.2f}"
        else:
            return f"{value:,.2f} {currency}"
    
    def _deduplicate_prices(self, prices: List[Dict[str, Any]]) -> List[Dict[str, Any]]:
        """Remove duplicate prices"""
        seen = set()
        unique = []
        
        for price in prices:
            key = (price['value'], price['currency'])
            if key not in seen:
                seen.add(key)
                unique.append(price)
        
        return unique
    
    def _determine_price_range(self, prices: List[Dict[str, Any]]) -> Optional[Dict[str, Any]]:
        """Determine price range from extracted prices"""
        if not prices:
            return None
        
        if len(prices) == 1:
            return {
                'min': prices[0],
                'max': prices[0],
                'range_type': 'single'
            }
        
        return {
            'min': prices[0],
            'max': prices[-1],
            'range_type': 'range'
        }


class LocationParserTool(BaseTool):
    """Tool for standardizing geographic information"""
    
    name: str = "location_parser"
    description: str = "Parse and standardize geographic location information"
    args_schema = LocationParserInput
    
    def __init__(self, **kwargs):
        super().__init__(**kwargs)
        self.location_patterns = [
            r'\b([A-Z][a-z]+(?:\s+[A-Z][a-z]+)*)\s*,\s*([A-Z]{2,3})\b',  # "New York, USA"
            r'\(([^)]+)\)',  # Location in parentheses
            r'(?:from|in|at|located in)\s+([A-Z][a-z]+(?:\s+[A-Z][a-z]+)*)',  # "from Malaysia"
        ]
        
        self.country_mappings = {
            'USA': {'name': 'United States', 'code': 'US', 'region': 'North America'},
            'US': {'name': 'United States', 'code': 'US', 'region': 'North America'},
            'Malaysia': {'name': 'Malaysia', 'code': 'MY', 'region': 'Southeast Asia'},
            'MY': {'name': 'Malaysia', 'code': 'MY', 'region': 'Southeast Asia'},
            'Singapore': {'name': 'Singapore', 'code': 'SG', 'region': 'Southeast Asia'},
            'SG': {'name': 'Singapore', 'code': 'SG', 'region': 'Southeast Asia'},
            'China': {'name': 'China', 'code': 'CN', 'region': 'East Asia'},
            'CN': {'name': 'China', 'code': 'CN', 'region': 'East Asia'},
            'India': {'name': 'India', 'code': 'IN', 'region': 'South Asia'},
            'IN': {'name': 'India', 'code': 'IN', 'region': 'South Asia'},
            'UK': {'name': 'United Kingdom', 'code': 'GB', 'region': 'Europe'},
            'GB': {'name': 'United Kingdom', 'code': 'GB', 'region': 'Europe'},
            'Germany': {'name': 'Germany', 'code': 'DE', 'region': 'Europe'},
            'DE': {'name': 'Germany', 'code': 'DE', 'region': 'Europe'},
        }
    
    async def execute(self, text: str, **kwargs) -> Dict[str, Any]:
        """Parse and standardize location information"""
        try:
            self.log_usage("location_parsing", success=True, text_length=len(text))
            
            locations = []
            
            # Extract locations using patterns
            for pattern in self.location_patterns:
                matches = re.findall(pattern, text, re.IGNORECASE)
                for match in matches:
                    if isinstance(match, tuple):
                        # Handle tuple matches (city, country)
                        if len(match) == 2:
                            city, country = match
                            location = self._standardize_location(f"{city}, {country}")
                        else:
                            location = self._standardize_location(match[0])
                    else:
                        location = self._standardize_location(match)
                    
                    if location:
                        locations.append(location)
            
            # Remove duplicates
            unique_locations = self._deduplicate_locations(locations)
            
            # Determine primary location
            primary_location = self._determine_primary_location(unique_locations, text)
            
            return self.format_success_response({
                'locations': unique_locations,
                'primary_location': primary_location,
                'total_found': len(unique_locations)
            })
            
        except Exception as e:
            self.log_usage("location_parsing", success=False, error=str(e))
            return self.handle_error(e, "Failed to parse locations")
    
    def _standardize_location(self, location_str: str) -> Optional[Dict[str, Any]]:
        """Standardize a location string"""
        location_clean = location_str.strip()
        
        # Check for known countries
        for key, info in self.country_mappings.items():
            if key.lower() in location_clean.lower():
                return {
                    'raw': location_clean,
                    'country': info['name'],
                    'country_code': info['code'],
                    'region': info['region'],
                    'standardized': True
                }
        
        # If not found in mappings, return as-is
        return {
            'raw': location_clean,
            'country': location_clean,
            'country_code': None,
            'region': None,
            'standardized': False
        }
    
    def _deduplicate_locations(self, locations: List[Dict[str, Any]]) -> List[Dict[str, Any]]:
        """Remove duplicate locations"""
        seen = set()
        unique = []
        
        for location in locations:
            key = location.get('country', location.get('raw', ''))
            if key not in seen:
                seen.add(key)
                unique.append(location)
        
        return unique
    
    def _determine_primary_location(self, locations: List[Dict[str, Any]], text: str) -> Optional[Dict[str, Any]]:
        """Determine the primary location from extracted locations"""
        if not locations:
            return None
        
        if len(locations) == 1:
            return locations[0]
        
        # Prefer standardized locations
        standardized = [loc for loc in locations if loc.get('standardized', False)]
        if standardized:
            return standardized[0]
        
        return locations[0]


class DataNormalizerTool(BaseTool):
    """Tool for normalizing specifications to standard formats"""
    
    name: str = "data_normalizer"
    description: str = "Normalize product specifications to standard formats"
    args_schema = DataNormalizerInput
    
    def __init__(self, **kwargs):
        super().__init__(**kwargs)
        self.normalization_rules = {
            'memory': {
                'patterns': [r'(\d+)\s*GB\s*(?:RAM|Memory|DDR[34]?)', r'(\d+)GB'],
                'format': lambda x: f"{x}GB",
                'unit': 'GB'
            },
            'storage': {
                'patterns': [r'(\d+)\s*(?:GB|TB)\s*(?:SSD|HDD|Storage)', r'(\d+)\s*(GB|TB)'],
                'format': lambda x, unit='GB': f"{x}{unit}",
                'unit': 'GB/TB'
            },
            'screen_size': {
                'patterns': [r'(\d+(?:\.\d+)?)\s*["\']?\s*(?:inch|in)', r'(\d+(?:\.\d+)?)"'],
                'format': lambda x: f"{x}\"",
                'unit': 'inches'
            },
            'processor_speed': {
                'patterns': [r'(\d+(?:\.\d+)?)\s*GHz', r'(\d+(?:\.\d+)?)\s*MHz'],
                'format': lambda x, unit='GHz': f"{x}{unit}",
                'unit': 'GHz/MHz'
            }
        }
    
    async def execute(self, specifications: Dict[str, Any], product_type: Optional[str] = None, **kwargs) -> Dict[str, Any]:
        """Normalize specifications to standard formats"""
        try:
            self.log_usage("data_normalization", success=True, spec_count=len(specifications))
            
            normalized_specs = {}
            normalization_log = []
            
            for key, value in specifications.items():
                normalized_value, log_entry = self._normalize_field(key, value, product_type)
                normalized_specs[key] = normalized_value
                if log_entry:
                    normalization_log.append(log_entry)
            
            # Apply product-specific normalizations
            if product_type:
                normalized_specs = self._apply_product_specific_rules(normalized_specs, product_type)
            
            return self.format_success_response({
                'normalized_specifications': normalized_specs,
                'normalization_log': normalization_log,
                'product_type': product_type
            })
            
        except Exception as e:
            self.log_usage("data_normalization", success=False, error=str(e))
            return self.handle_error(e, "Failed to normalize specifications")
    
    def _normalize_field(self, field_name: str, value: Any, product_type: Optional[str]) -> Tuple[Any, Optional[Dict[str, Any]]]:
        """Normalize a single field"""
        if not isinstance(value, (str, list)):
            return value, None
        
        # Handle list values
        if isinstance(value, list):
            normalized_list = []
            for item in value:
                normalized_item, _ = self._normalize_field(field_name, item, product_type)
                normalized_list.append(normalized_item)
            return normalized_list, None
        
        # Handle string values
        original_value = value
        normalized_value = value
        
        # Check for known normalization rules
        for rule_name, rule in self.normalization_rules.items():
            if rule_name.lower() in field_name.lower():
                for pattern in rule['patterns']:
                    match = re.search(pattern, value, re.IGNORECASE)
                    if match:
                        if len(match.groups()) == 1:
                            normalized_value = rule['format'](match.group(1))
                        elif len(match.groups()) == 2:
                            normalized_value = rule['format'](match.group(1), match.group(2))
                        
                        return normalized_value, {
                            'field': field_name,
                            'original': original_value,
                            'normalized': normalized_value,
                            'rule': rule_name
                        }
        
        # Apply general text cleaning
        cleaned_value = self._clean_text(value)
        if cleaned_value != original_value:
            return cleaned_value, {
                'field': field_name,
                'original': original_value,
                'normalized': cleaned_value,
                'rule': 'text_cleaning'
            }
        
        return value, None
    
    def _clean_text(self, text: str) -> str:
        """Apply general text cleaning"""
        # Remove extra whitespace
        cleaned = re.sub(r'\s+', ' ', text.strip())
        
        # Standardize common abbreviations
        replacements = {
            r'\bGB\b': 'GB',
            r'\bTB\b': 'TB',
            r'\bRAM\b': 'RAM',
            r'\bSSD\b': 'SSD',
            r'\bHDD\b': 'HDD',
            r'\binch\b': '"',
            r'\bin\b': '"',
        }
        
        for pattern, replacement in replacements.items():
            cleaned = re.sub(pattern, replacement, cleaned, flags=re.IGNORECASE)
        
        return cleaned
    
    def _apply_product_specific_rules(self, specs: Dict[str, Any], product_type: str) -> Dict[str, Any]:
        """Apply product-specific normalization rules"""
        if product_type == 'laptop':
            return self._normalize_laptop_specs(specs)
        elif product_type == 'printer':
            return self._normalize_printer_specs(specs)
        else:
            return specs
    
    def _normalize_laptop_specs(self, specs: Dict[str, Any]) -> Dict[str, Any]:
        """Apply laptop-specific normalizations"""
        normalized = specs.copy()
        
        # Standardize processor information
        if 'processor' in normalized:
            proc = normalized['processor']
            if isinstance(proc, str):
                # Standardize Intel processor names
                proc = re.sub(r'\bi([3579])\b', r'Intel Core i\1', proc, flags=re.IGNORECASE)
                normalized['processor'] = proc
        
        return normalized
    
    def _normalize_printer_specs(self, specs: Dict[str, Any]) -> Dict[str, Any]:
        """Apply printer-specific normalizations"""
        normalized = specs.copy()
        
        # Standardize printer type
        if 'type' in normalized:
            printer_type = normalized['type']
            if isinstance(printer_type, str):
                printer_type = printer_type.title()  # Capitalize first letter
                normalized['type'] = printer_type
        
        return normalized