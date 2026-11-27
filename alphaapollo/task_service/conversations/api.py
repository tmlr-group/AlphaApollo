"""Conversation resources at the public service boundary."""


def read_collection(service):
    return service.conversations.inventory()


def read_conversation(service, identity):
    with service.lock:
        return {"conversation": service.conversations.view(service.conversations.read(identity))}


def mutate(service, parts, body):
    return (
        service.conversations.create(body)
        if len(parts) == 3
        else service.conversations.mutate(parts[3], parts[4], body)
    )
