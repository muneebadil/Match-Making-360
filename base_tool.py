import logging
from typing import Any, Dict
from pydantic import BaseModel, ValidationError

class BaseTool:
    """Base class for all tools."""
    name: str = "base_tool"
    description: str = "Base tool description"
    args_schema: BaseModel = BaseModel

    def __init__(self, **kwargs):
        self.logger = logging.getLogger(self.name)
        self.config = kwargs.get('config', {})

    def get_config(self, key: str, default: Any = None) -> Any:
        """Get configuration value."""
        return self.config.get(key, default)

    def validate_input(self, **kwargs) -> Dict[str, Any]:
        """Validate input arguments against the tool's schema."""
        try:
            return self.args_schema(**kwargs).dict()
        except ValidationError as e:
            raise ValueError(f"Invalid input for {self.name}: {e}")

    def format_success_response(self, data: Any, message: str = "") -> Dict[str, Any]:
        """Format a successful tool response."""
        return {"status": "success", "data": data, "message": message}

    def handle_error(self, error: Exception, message: str = "") -> Dict[str, Any]:
        """Handle tool errors and format an error response."""
        self.logger.error(f"Tool {self.name} failed: {error}")
        return {"status": "error", "message": message or str(error), "error": str(error)}

    def log_usage(self, action: str, success: bool, **kwargs):
        """Log tool usage."""
        status = "SUCCESS" if success else "FAILED"
        self.logger.info(f"Tool usage: {self.name}.{action} - {status}", extra=kwargs)

    async def execute(self, **kwargs) -> Dict[str, Any]:
        """Execute the tool's main logic."""
        raise NotImplementedError("Execute method must be implemented by subclasses")
