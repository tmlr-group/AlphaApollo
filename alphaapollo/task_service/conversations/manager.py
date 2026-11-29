"""Conversation indexes over canonical runs; pending input never dispatches on read.

Branches reuse completed answers with settled read-only or approved Python
evidence. They share the registered filesystem and revalidate its manifest.
"""

from alphaapollo.task_service.conversations.actions import ConversationActions
from alphaapollo.task_service.conversations.index import ConversationIndex
from alphaapollo.task_service.conversations.inputs import ConversationInputs
from alphaapollo.task_service.conversations.notes import ProjectNotes


class Conversations(ConversationIndex, ConversationInputs, ConversationActions):
    def __init__(self, service):
        self.service = service
        self.root = service.state / ".conversations"
        self.root.mkdir(mode=0o700, exist_ok=True)
        self.notes = ProjectNotes(service.state)
