"""Shared request errors for task, conversation and model APIs."""


class RequestError(Exception):
    def __init__(self, code, message, status=400):
        super().__init__(message)
        self.code, self.status = code, status
