"""
Gmail API integration tools with OAuth2 authentication
"""
import os
import json
import re
from datetime import datetime
from typing import Dict, List, Any, Optional
from pydantic import BaseModel, Field
import google.generativeai as genai
try:
    from google.auth.transport.requests import Request
    from google.oauth2.credentials import Credentials
    from google_auth_oauthlib.flow import InstalledAppFlow
    from googleapiclient.discovery import build
    from googleapiclient.errors import HttpError
    GMAIL_AVAILABLE = True
except ImportError:
    GMAIL_AVAILABLE = False
    # Mock classes for testing
    class Request:
        pass
    class Credentials:
        @classmethod
        def from_authorized_user_file(cls, *args, **kwargs):
            return cls()
        def refresh(self, *args):
            pass
        @property
        def valid(self):
            return True
        @property
        def expired(self):
            return False
        @property
        def refresh_token(self):
            return "mock_token"
        def to_json(self):
            return "{}"
    class InstalledAppFlow:
        @classmethod
        def from_client_secrets_file(cls, *args, **kwargs):
            return cls()
        def run_local_server(self, *args, **kwargs):
            return Credentials()
    def build(*args, **kwargs):
        return None
    class HttpError(Exception):
        pass
import base64
import email
from email.mime.text import MIMEText
from base_tool import BaseTool

# Gmail API scopes
SCOPES = [
    'https://www.googleapis.com/auth/gmail.readonly',
    'https://www.googleapis.com/auth/gmail.send',
    'https://www.googleapis.com/auth/gmail.modify'
]


class GmailReaderInput(BaseModel):
    """Input schema for Gmail reader"""
    query: str = Field(default="is:unread", description="Gmail search query")
    max_results: int = Field(default=10, description="Maximum number of emails to fetch")
    label_ids: Optional[List[str]] = Field(default=None, description="Label IDs to filter by")


class EmailClassifierInput(BaseModel):
    """Input schema for email classifier"""
    email_content: str = Field(..., description="Email content to classify")
    subject: str = Field(..., description="Email subject")
    sender: str = Field(..., description="Email sender")


class MetadataExtractorInput(BaseModel):
    """Input schema for metadata extractor"""
    email_data: Dict[str, Any] = Field(..., description="Raw email data from Gmail API")


class SpamDetectorInput(BaseModel):
    """Input schema for spam detector"""
    email_content: str = Field(..., description="Email content to analyze")
    subject: str = Field(..., description="Email subject")
    sender: str = Field(..., description="Email sender")
    headers: Dict[str, str] = Field(default_factory=dict, description="Email headers")


class GmailReader(BaseTool):
    """Tool for reading emails from Gmail using OAuth2 authentication"""
    
    name: str = "gmail_reader"
    description: str = "Reads emails from Gmail inbox using Gmail API with OAuth2 authentication"
    args_schema = GmailReaderInput
    
    def __init__(self, **kwargs):
        super().__init__(**kwargs)
        self.service = None
        self.credentials_path = self.get_config('gmail.credentials_path', 'config/gmail_credentials.json')
        self.token_path = self.get_config('gmail.token_path', 'config/gmail_token.json')
    
    def _authenticate(self):
        """Authenticate with Gmail API using OAuth2"""
        creds = None
        
        # Load existing token
        if os.path.exists(self.token_path):
            creds = Credentials.from_authorized_user_file(self.token_path, SCOPES)
        
        # If no valid credentials, get new ones
        if not creds or not creds.valid:
            if creds and creds.expired and creds.refresh_token:
                creds.refresh(Request())
            else:
                if not os.path.exists(self.credentials_path):
                    raise FileNotFoundError(f"Gmail credentials file not found: {self.credentials_path}")
                
                flow = InstalledAppFlow.from_client_secrets_file(self.credentials_path, SCOPES)
                creds = flow.run_local_server(port=0)
            
            # Save credentials for next run
            with open(self.token_path, 'w') as token:
                token.write(creds.to_json())
        
        self.service = build('gmail', 'v1', credentials=creds)
        self.logger.info("Gmail API authentication successful")
    
    def execute(self, **kwargs) -> Dict[str, Any]:
        """Read emails from Gmail"""
        try:
            validated_input = self.validate_input(**kwargs)
            
            if not self.service:
                self._authenticate()
            
            # Search for messages
            results = self.service.users().messages().list(
                userId='me',
                q=validated_input['query'],
                maxResults=validated_input['max_results'],
                labelIds=validated_input.get('label_ids')
            ).execute()
            
            messages = results.get('messages', [])
            
            if not messages:
                return self.format_success_response([], "No messages found")
            
            # Fetch full message details
            emails = []
            for message in messages:
                try:
                    msg = self.service.users().messages().get(
                        userId='me',
                        id=message['id'],
                        format='full'
                    ).execute()
                    
                    email_data = self._parse_email(msg)
                    emails.append(email_data)
                    
                except HttpError as e:
                    self.logger.warning(f"Failed to fetch message {message['id']}: {e}")
                    continue
            
            self.log_usage('read_emails', success=True, count=len(emails))
            return self.format_success_response(emails, f"Successfully read {len(emails)} emails")
            
        except Exception as e:
            self.log_usage('read_emails', success=False, error=str(e))
            return self.handle_error(e, "Failed to read emails from Gmail")
    
    def _parse_email(self, message: Dict[str, Any]) -> Dict[str, Any]:
        """Parse Gmail message into structured format"""
        headers = {h['name']: h['value'] for h in message['payload'].get('headers', [])}
        
        # Extract body
        body = self._extract_body(message['payload'])
        
        return {
            'id': message['id'],
            'thread_id': message['threadId'],
            'label_ids': message.get('labelIds', []),
            'snippet': message.get('snippet', ''),
            'subject': headers.get('Subject', ''),
            'sender': headers.get('From', ''),
            'recipient': headers.get('To', ''),
            'date': headers.get('Date', ''),
            'body': body,
            'headers': headers,
            'internal_date': message.get('internalDate'),
            'size_estimate': message.get('sizeEstimate')
        }
    
    def _extract_body(self, payload: Dict[str, Any]) -> str:
        """Extract email body from payload"""
        body = ""
        
        if 'parts' in payload:
            for part in payload['parts']:
                if part['mimeType'] == 'text/plain':
                    data = part['body'].get('data')
                    if data:
                        body = base64.urlsafe_b64decode(data).decode('utf-8')
                        break
                elif part['mimeType'] == 'text/html' and not body:
                    data = part['body'].get('data')
                    if data:
                        body = base64.urlsafe_b64decode(data).decode('utf-8')
        else:
            if payload['mimeType'] == 'text/plain':
                data = payload['body'].get('data')
                if data:
                    body = base64.urlsafe_b64decode(data).decode('utf-8')
        
        return body
    
    def apply_label(self, message_id: str, label_name: str) -> bool:
        """Apply a label to an email"""
        try:
            # Get or create label
            labels = self.service.users().labels().list(userId='me').execute()
            label_id = None
            
            for label in labels.get('labels', []):
                if label['name'] == label_name:
                    label_id = label['id']
                    break
            
            if not label_id:
                # Create new label
                label_object = {
                    'name': label_name,
                    'labelListVisibility': 'labelShow',
                    'messageListVisibility': 'show'
                }
                created_label = self.service.users().labels().create(
                    userId='me',
                    body=label_object
                ).execute()
                label_id = created_label['id']
            
            # Apply label
            self.service.users().messages().modify(
                userId='me',
                id=message_id,
                body={'addLabelIds': [label_id]}
            ).execute()
            
            return True
            
        except Exception as e:
            self.logger.error(f"Failed to apply label {label_name} to message {message_id}: {e}")
            return False


class EmailClassifier(BaseTool):
    """Tool for classifying emails as BUY/SELL/SPAM using LLM"""
    
    name: str = "email_classifier"
    description: str = "Classifies emails as BUY, SELL, or SPAM requests using LLM analysis"
    args_schema = EmailClassifierInput
    
    async def execute(self, **kwargs) -> Dict[str, Any]:
        """Classify email content"""
        try:
            validated_input = self.validate_input(**kwargs)
            
            # Prepare prompt for LLM
            prompt = self._build_classification_prompt(
                validated_input['email_content'],
                validated_input['subject'],
                validated_input['sender']
            )
            gemini_response = genai.GenerativeModel("models/gemini-flash-latest").generate_content(prompt)
            classification = self._parse_classification_response(gemini_response.text)

            # # Call LLM for classification
            # response = await self.llm_manager.call_llm(
            #     task_type='email_classification',
            #     prompt=prompt,
            #     max_tokens=100,
            #     temperature=0.1
            # )
            
            # # Parse response
            # classification = self._parse_classification_response(response.content if hasattr(response, 'content') else str(response))
            
            self.log_usage('classify_email', success=True, classification=classification['classification'])
            return self.format_success_response(classification, "Email classified successfully")
            
        except Exception as e:
            self.log_usage('classify_email', success=False, error=str(e))
            return self.handle_error(e, "Failed to classify email")
    
    def _build_classification_prompt(self, content: str, subject: str, sender: str) -> str:
        """Build prompt for email classification"""
        return f"""
Classify the following email as either "BUY", "SELL", or "SPAM".

Subject: {subject}
Sender: {sender}
Content: {content[:1500]}

Classification criteria:
- BUY: Email contains requests to purchase products, "WTB" (Want to Buy), "Looking for", "Need to buy", buyer inquiries
- SELL: Email contains offers to sell products, "WTS" (Want to Sell), "For sale", "Available", supplier offers
- SPAM: Email is promotional, unrelated to B2B trading, suspicious, or contains spam patterns

Examples:
- "WTB: 500 Dell laptops" → BUY
- "WTS: Canon printers available" → SELL  
- "Make money fast from home" → SPAM

Respond with only one word: BUY, SELL, or SPAM

Classification:"""
    
    def _parse_classification_response(self, response: str) -> Dict[str, Any]:
        """Parse LLM classification response"""
        response = response.strip().upper()
        
        if 'BUY' in response:
            classification = 'BUY'
            confidence = 0.9
        elif 'SELL' in response:
            classification = 'SELL'
            confidence = 0.9
        elif 'SPAM' in response:
            classification = 'SPAM'
            confidence = 0.9
        else:
            classification = 'UNKNOWN'
            confidence = 0.1
        
        return {
            'classification': classification,
            'confidence': confidence,
            'raw_response': response
        }


class MetadataExtractor(BaseTool):
    """Tool for extracting metadata from email data"""
    
    name: str = "metadata_extractor"
    description: str = "Extracts structured metadata from email data including sender, timestamp, and urgency indicators"
    args_schema = MetadataExtractorInput
    
    def execute(self, **kwargs) -> Dict[str, Any]:
        """Extract metadata from email"""
        try:
            validated_input = self.validate_input(**kwargs)
            email_data = validated_input['email_data']
            
            metadata = {
                'sender_email': self._extract_sender_email(email_data.get('sender', '')),
                'sender_name': self._extract_sender_name(email_data.get('sender', '')),
                'recipient_email': self._extract_sender_email(email_data.get('recipient', '')),
                'timestamp': self._parse_timestamp(email_data.get('date', '')),
                'subject': email_data.get('subject', ''),
                'urgency_score': self._calculate_urgency(email_data),
                'thread_id': email_data.get('thread_id'),
                'message_id': email_data.get('id'),
                'size_estimate': email_data.get('size_estimate', 0),
                'labels': email_data.get('label_ids', [])
            }
            
            self.log_usage('extract_metadata', success=True)
            return self.format_success_response(metadata, "Metadata extracted successfully")
            
        except Exception as e:
            self.log_usage('extract_metadata', success=False, error=str(e))
            return self.handle_error(e, "Failed to extract metadata")
    
    def _extract_sender_email(self, sender: str) -> str:
        """Extract email address from sender string"""
        email_pattern = r'<([^>]+)>|([a-zA-Z0-9._%+-]+@[a-zA-Z0-9.-]+\.[a-zA-Z]{2,})'
        match = re.search(email_pattern, sender)
        if match:
            return match.group(1) or match.group(2)
        return sender.strip()
    
    def _extract_sender_name(self, sender: str) -> str:
        """Extract sender name from sender string"""
        if '<' in sender:
            name = sender.split('<')[0].strip().strip('"')
            return name if name else self._extract_sender_email(sender)
        return self._extract_sender_email(sender)
    
    def _parse_timestamp(self, date_str: str) -> Optional[datetime]:
        """Parse email timestamp"""
        if not date_str:
            return None
        
        try:
            # Try parsing common email date formats
            from email.utils import parsedate_to_datetime
            return parsedate_to_datetime(date_str)
        except Exception:
            return None
    
    def _calculate_urgency(self, email_data: Dict[str, Any]) -> float:
        """Calculate urgency score based on email content and metadata"""
        urgency_score = 0.0
        
        subject = email_data.get('subject', '').lower()
        body = email_data.get('body', '').lower()
        
        # Urgency keywords
        urgent_keywords = ['urgent', 'asap', 'immediate', 'rush', 'emergency', 'critical']
        time_keywords = ['today', 'now', 'quickly', 'fast', 'soon']
        
        # Check subject for urgency
        for keyword in urgent_keywords:
            if keyword in subject:
                urgency_score += 0.3
        
        for keyword in time_keywords:
            if keyword in subject:
                urgency_score += 0.2
        
        # Check body for urgency (with lower weight)
        for keyword in urgent_keywords:
            if keyword in body:
                urgency_score += 0.1
        
        # Check for exclamation marks
        urgency_score += min(subject.count('!') * 0.1, 0.2)
        
        # Check for all caps words
        words = subject.split()
        caps_ratio = sum(1 for word in words if word.isupper() and len(word) > 2) / max(len(words), 1)
        urgency_score += caps_ratio * 0.2
        
        return min(urgency_score, 1.0)


class SpamDetector(BaseTool):
    """Tool for detecting spam emails using pattern-based and ML-based detection"""
    
    name: str = "spam_detector"
    description: str = "Detects spam emails using pattern recognition and content analysis"
    args_schema = SpamDetectorInput
    
    async def execute(self, **kwargs) -> Dict[str, Any]:
        """Detect if email is spam"""
        try:
            validated_input = self.validate_input(**kwargs)
            
            spam_score = 0.0
            reasons = []
            
            # Pattern-based detection
            pattern_score, pattern_reasons = self._pattern_based_detection(
                validated_input['email_content'],
                validated_input['subject'],
                validated_input['sender'],
                validated_input['headers']
            )
            
            spam_score += pattern_score
            reasons.extend(pattern_reasons)
            
            # Content-based detection using LLM
            if spam_score < 0.7:  # Only use LLM if not already clearly spam
                llm_score, llm_reason = await self._llm_based_detection(
                    validated_input['email_content'],
                    validated_input['subject']
                )
                spam_score += llm_score * 0.5  # Weight LLM detection lower
                if llm_reason:
                    reasons.append(llm_reason)
            
            is_spam = spam_score > 0.6
            
            result = {
                'is_spam': is_spam,
                'spam_score': min(spam_score, 1.0),
                'reasons': reasons,
                'confidence': min(spam_score, 1.0) if is_spam else 1.0 - min(spam_score, 1.0)
            }
            
            self.log_usage('detect_spam', success=True, is_spam=is_spam, spam_score=spam_score)
            return self.format_success_response(result, "Spam detection completed")
            
        except Exception as e:
            self.log_usage('detect_spam', success=False, error=str(e))
            return self.handle_error(e, "Failed to detect spam")
    
    def _pattern_based_detection(self, content: str, subject: str, sender: str, headers: Dict[str, str]) -> tuple:
        """Pattern-based spam detection"""
        spam_score = 0.0
        reasons = []
        
        content_lower = content.lower()
        subject_lower = subject.lower()
        
        # Spam keywords
        spam_keywords = [
            'viagra', 'cialis', 'lottery', 'winner', 'congratulations',
            'free money', 'make money fast', 'work from home',
            'click here', 'act now', 'limited time', 'special offer'
        ]
        
        for keyword in spam_keywords:
            if keyword in content_lower or keyword in subject_lower:
                spam_score += 0.3
                reasons.append(f"Contains spam keyword: {keyword}")
        
        # Suspicious patterns
        if re.search(r'\$\d+', subject):
            spam_score += 0.2
            reasons.append("Subject contains money amounts")
        
        if len(re.findall(r'!', subject)) > 2:
            spam_score += 0.2
            reasons.append("Excessive exclamation marks in subject")
        
        if re.search(r'[A-Z]{5,}', subject):
            spam_score += 0.2
            reasons.append("Excessive caps in subject")
        
        # Check sender reputation
        sender_lower = sender.lower()
        suspicious_domains = ['tempmail', 'guerrillamail', '10minutemail']
        for domain in suspicious_domains:
            if domain in sender_lower:
                spam_score += 0.4
                reasons.append(f"Suspicious sender domain: {domain}")
        
        # Check for missing or suspicious headers
        if not headers.get('Message-ID'):
            spam_score += 0.1
            reasons.append("Missing Message-ID header")
        
        return spam_score, reasons
    
    async def _llm_based_detection(self, content: str, subject: str) -> tuple:
        """LLM-based spam detection"""
        try:
            prompt = f"""
Analyze the following email for spam characteristics:

Subject: {subject}
Content: {content[:500]}

Is this email spam? Consider:
- Promotional content unrelated to B2B trading
- Suspicious offers or requests
- Poor grammar or formatting
- Requests for personal information
- Generic marketing content

Respond with: SPAM or NOT_SPAM followed by a brief reason.

Analysis:"""
            
            # response = await self.llm_manager.call_llm(
            #     task_type='email_classification',
            #     prompt=prompt,
            #     max_tokens=100,
            #     temperature=0.1
            # )
            
            # response_text = response.content if hasattr(response, 'content') else str(response)
            gemini_response = genai.GenerativeModel("models/gemini-flash-latest").generate_content(prompt)
            response_text = gemini_response.text
            
            if 'SPAM' in response_text.upper() and 'NOT_SPAM' not in response_text.upper():
                return 0.6, f"LLM detected spam: {response_text.strip()}"
            else:
                return 0.0, None
                
        except Exception as e:
            self.logger.warning(f"LLM spam detection failed: {e}")
            return 0.0, None