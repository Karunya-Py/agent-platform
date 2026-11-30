# Tools will also have their own seperate class for the spine insted of a arrayof just tools names

class Tool:
    def __init__(self, name, func, description=None, schema=None):
        self.name = name
        self.func = func
        self.description = description
        self.schema = schema or {"type": "object", "properties": {}}

    def run(self, args):
        # Validate the arguments against the schema, but in hindsight any tool_call with invalid args 
        # will throw an error and be logged in the memory, so this is not strictly necessary.
        if not isinstance(args, dict):
            return f"Error running tool {self.name}: arguments must be a dict"

        missing = [k for k in self.schema.get("required", []) if k not in args]
        if missing:
            return f"Error running tool {self.name}: missing {', '.join(missing)}"

        try:
            return self.func(**args)
        except Exception as e:
            return f"Error running tool {self.name}: {str(e)}"