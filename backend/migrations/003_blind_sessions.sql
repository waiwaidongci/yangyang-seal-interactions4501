-- Sealed blind-panel evaluation: sessions (场), per-candidate seals and the
-- global confirmation-order ledger plus the shared blind-sample registry.

CREATE TABLE blind_sessions (
    id uuid PRIMARY KEY,
    code text NOT NULL UNIQUE,
    dataset_id uuid NOT NULL REFERENCES datasets(id),
    created_by uuid NOT NULL REFERENCES users(id),
    status text NOT NULL DEFAULT 'registered'
        CHECK (status IN ('registered','sealing','sealed','revealed')),
    candidate_alphas jsonb NOT NULL CHECK (jsonb_typeof(candidate_alphas) = 'array'),
    gain_line double precision NOT NULL DEFAULT 0.05,
    panel_revision integer NOT NULL DEFAULT 1 CHECK (panel_revision >= 1),
    training_ids jsonb NOT NULL CHECK (jsonb_typeof(training_ids) = 'array'),
    blind_ids jsonb NOT NULL CHECK (jsonb_typeof(blind_ids) = 'array'),
    panel_history jsonb NOT NULL DEFAULT '[]'::jsonb,
    blind_stale boolean NOT NULL DEFAULT false,
    stale_from_seq bigint,
    stale_session_id uuid REFERENCES blind_sessions(id),
    sealed_at timestamptz,
    sealed_seq bigint,
    unblinded_at timestamptz,
    unblind_seq bigint,
    evaluation jsonb,
    request_key text,
    created_at timestamptz NOT NULL DEFAULT now(),
    updated_at timestamptz NOT NULL DEFAULT now(),
    UNIQUE (created_by, request_key),
    CHECK ((status IN ('sealed','revealed')) = (sealed_at IS NOT NULL AND sealed_seq IS NOT NULL)),
    CHECK ((status = 'revealed') = (unblinded_at IS NOT NULL AND unblind_seq IS NOT NULL AND evaluation IS NOT NULL)),
    CHECK (status IN ('registered','sealing') OR blind_stale = false)
);

CREATE TABLE blind_samples (
    sample_key char(64) PRIMARY KEY,
    dataset_id uuid NOT NULL REFERENCES datasets(id),
    dataset_checksum char(64) NOT NULL,
    observation_id text NOT NULL,
    features jsonb NOT NULL CHECK (jsonb_typeof(features) = 'object'),
    peel_n double precision NOT NULL CHECK (peel_n BETWEEN 0 AND 40),
    status text NOT NULL DEFAULT 'sealed' CHECK (status IN ('sealed','revealed')),
    revealed_by uuid REFERENCES blind_sessions(id),
    reveal_seq bigint,
    revealed_at timestamptz,
    first_seen_at timestamptz NOT NULL DEFAULT now(),
    UNIQUE (dataset_id, observation_id),
    CHECK ((status = 'revealed') = (revealed_by IS NOT NULL AND reveal_seq IS NOT NULL AND revealed_at IS NOT NULL))
);

CREATE TABLE blind_candidate_seals (
    id uuid PRIMARY KEY,
    session_id uuid NOT NULL REFERENCES blind_sessions(id) ON DELETE CASCADE,
    panel_revision integer NOT NULL CHECK (panel_revision >= 1),
    candidate_index integer NOT NULL CHECK (candidate_index >= 0),
    alpha double precision NOT NULL CHECK (alpha BETWEEN 0.01 AND 20),
    candidate_key text NOT NULL,
    predictions jsonb NOT NULL CHECK (jsonb_typeof(predictions) = 'object'),
    seal_hash char(64) NOT NULL,
    training_fingerprint char(64) NOT NULL,
    confirmation_seq bigint,
    sealed_by uuid REFERENCES users(id),
    sealed_at timestamptz NOT NULL DEFAULT now(),
    superseded boolean NOT NULL DEFAULT false,
    UNIQUE (session_id, panel_revision, candidate_index),
    UNIQUE (session_id, panel_revision, alpha)
);

CREATE TABLE blind_confirmations (
    seq bigint GENERATED ALWAYS AS IDENTITY PRIMARY KEY,
    session_id uuid NOT NULL REFERENCES blind_sessions(id) ON DELETE CASCADE,
    action text NOT NULL CHECK (action IN ('session_created','candidate_seal','session_sealed','unblind','rebase')),
    panel_revision integer NOT NULL,
    candidate_index integer,
    actor_id uuid REFERENCES users(id),
    detail jsonb NOT NULL DEFAULT '{}'::jsonb CHECK (jsonb_typeof(detail) = 'object'),
    confirmed_at timestamptz NOT NULL DEFAULT now()
);

CREATE INDEX blind_sessions_recent ON blind_sessions (created_at DESC, id DESC);
CREATE INDEX blind_sessions_status ON blind_sessions (status, created_at DESC);
CREATE INDEX blind_samples_dataset ON blind_samples (dataset_id, observation_id);
CREATE INDEX blind_samples_checksum ON blind_samples (dataset_checksum, observation_id);
CREATE INDEX blind_samples_reveal ON blind_samples (status, reveal_seq);
CREATE INDEX blind_seals_session ON blind_candidate_seals (session_id, panel_revision, candidate_index);
CREATE INDEX blind_confirmations_session ON blind_confirmations (session_id, seq);
