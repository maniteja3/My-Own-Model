CREATE TABLE IF NOT EXISTS conversations (
    id UUID PRIMARY KEY,
    user_id UUID NOT NULL,
    title TEXT NOT NULL CHECK (char_length(title) BETWEEN 1 AND 160),
    summary TEXT,
    created_at TIMESTAMPTZ NOT NULL DEFAULT now(),
    updated_at TIMESTAMPTZ NOT NULL DEFAULT now(),
    UNIQUE (id, user_id)
);

CREATE INDEX IF NOT EXISTS idx_conversations_user_updated
    ON conversations (user_id, updated_at DESC);

CREATE TABLE IF NOT EXISTS messages (
    id UUID PRIMARY KEY,
    conversation_id UUID NOT NULL,
    user_id UUID NOT NULL,
    role TEXT NOT NULL CHECK (role IN ('user', 'assistant')),
    content TEXT NOT NULL CHECK (char_length(content) BETWEEN 1 AND 100000),
    created_at TIMESTAMPTZ NOT NULL DEFAULT now(),
    CONSTRAINT fk_messages_conversation_owner
        FOREIGN KEY (conversation_id, user_id)
        REFERENCES conversations (id, user_id)
        ON DELETE CASCADE
);

CREATE INDEX IF NOT EXISTS idx_messages_owner_conversation_created
    ON messages (user_id, conversation_id, created_at, id);

CREATE TABLE IF NOT EXISTS user_memories (
    id UUID PRIMARY KEY,
    user_id UUID NOT NULL,
    memory_text TEXT NOT NULL CHECK (char_length(memory_text) BETWEEN 1 AND 4000),
    source_conversation_id UUID,
    created_at TIMESTAMPTZ NOT NULL DEFAULT now(),
    updated_at TIMESTAMPTZ NOT NULL DEFAULT now()
);

CREATE INDEX IF NOT EXISTS idx_user_memories_owner_updated
    ON user_memories (user_id, updated_at DESC);

CREATE INDEX IF NOT EXISTS idx_user_memories_search
    ON user_memories
    USING GIN (to_tsvector('simple', memory_text));
