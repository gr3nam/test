-- PDF 멀티유저 RAG용 Supabase 스키마 (multi-session-ref.sql 확장 + RLS)
-- SQL Editor에서 한 번 실행하세요. 기존 public.sessions 등이 있으면 DROP 후 실행 권장.

create extension if not exists vector;
create extension if not exists pgcrypto;

drop table if exists public.session_documents cascade;
drop table if exists public.messages cascade;
drop table if exists public.documents cascade;
drop table if exists public.sessions cascade;

create table public.sessions (
  id uuid primary key default gen_random_uuid(),
  user_id uuid not null references auth.users (id) on delete cascade,
  title text not null default 'New Chat',
  created_at timestamptz not null default now(),
  updated_at timestamptz not null default now()
);

create table public.messages (
  id bigserial primary key,
  session_id uuid not null references public.sessions (id) on delete cascade,
  role text not null check (role in ('user', 'ai')),
  content text not null,
  created_at timestamptz not null default now()
);

create table public.documents (
  id bigserial primary key,
  user_id uuid not null references auth.users (id) on delete cascade,
  content_hash text not null,
  content text not null,
  source_file text not null,
  metadata jsonb not null default '{}'::jsonb,
  embedding vector(1536) not null,
  created_at timestamptz not null default now(),
  unique (user_id, content_hash)
);

create table public.session_documents (
  session_id uuid not null references public.sessions (id) on delete cascade,
  document_id bigint not null references public.documents (id) on delete cascade,
  created_at timestamptz not null default now(),
  primary key (session_id, document_id)
);

create index if not exists idx_sessions_user_updated on public.sessions (user_id, updated_at desc);
create index if not exists idx_messages_session_created on public.messages (session_id, created_at);
create index if not exists idx_documents_embedding_ivfflat on public.documents using ivfflat (embedding vector_cosine_ops) with (lists = 100);
create index if not exists idx_session_documents_session on public.session_documents (session_id);
create index if not exists idx_documents_user_source on public.documents (user_id, source_file);

create or replace function public.set_updated_at()
returns trigger
language plpgsql
as $$
begin
  new.updated_at = now();
  return new;
end;
$$;

drop trigger if exists trg_sessions_set_updated_at on public.sessions;
create trigger trg_sessions_set_updated_at
before update on public.sessions
for each row execute function public.set_updated_at();

alter table public.sessions enable row level security;
alter table public.messages enable row level security;
alter table public.documents enable row level security;
alter table public.session_documents enable row level security;

drop policy if exists "sessions_select_own" on public.sessions;
drop policy if exists "sessions_insert_own" on public.sessions;
drop policy if exists "sessions_update_own" on public.sessions;
drop policy if exists "sessions_delete_own" on public.sessions;

create policy "sessions_select_own" on public.sessions for select to authenticated
  using (user_id = (select auth.uid()));

create policy "sessions_insert_own" on public.sessions for insert to authenticated
  with check (user_id = (select auth.uid()));

create policy "sessions_update_own" on public.sessions for update to authenticated
  using (user_id = (select auth.uid()))
  with check (user_id = (select auth.uid()));

create policy "sessions_delete_own" on public.sessions for delete to authenticated
  using (user_id = (select auth.uid()));

drop policy if exists "messages_select_own" on public.messages;
drop policy if exists "messages_insert_own" on public.messages;
drop policy if exists "messages_delete_own" on public.messages;

create policy "messages_select_own" on public.messages for select to authenticated
  using (
    exists (
      select 1 from public.sessions s
      where s.id = messages.session_id and s.user_id = (select auth.uid())
    )
  );

create policy "messages_insert_own" on public.messages for insert to authenticated
  with check (
    exists (
      select 1 from public.sessions s
      where s.id = messages.session_id and s.user_id = (select auth.uid())
    )
  );

create policy "messages_delete_own" on public.messages for delete to authenticated
  using (
    exists (
      select 1 from public.sessions s
      where s.id = messages.session_id and s.user_id = (select auth.uid())
    )
  );

drop policy if exists "documents_select_own" on public.documents;
drop policy if exists "documents_insert_own" on public.documents;
drop policy if exists "documents_delete_own" on public.documents;

create policy "documents_select_own" on public.documents for select to authenticated
  using (user_id = (select auth.uid()));

create policy "documents_insert_own" on public.documents for insert to authenticated
  with check (user_id = (select auth.uid()));

create policy "documents_delete_own" on public.documents for delete to authenticated
  using (user_id = (select auth.uid()));

drop policy if exists "sd_select_own" on public.session_documents;
drop policy if exists "sd_insert_own" on public.session_documents;
drop policy if exists "sd_update_own" on public.session_documents;
drop policy if exists "sd_delete_own" on public.session_documents;

create policy "sd_select_own" on public.session_documents for select to authenticated
  using (
    exists (
      select 1 from public.sessions s
      where s.id = session_documents.session_id and s.user_id = (select auth.uid())
    )
  );

create policy "sd_insert_own" on public.session_documents for insert to authenticated
  with check (
    exists (
      select 1 from public.sessions s
      where s.id = session_documents.session_id and s.user_id = (select auth.uid())
    )
  );

create policy "sd_update_own" on public.session_documents for update to authenticated
  using (
    exists (
      select 1 from public.sessions s
      where s.id = session_documents.session_id and s.user_id = (select auth.uid())
    )
  )
  with check (
    exists (
      select 1 from public.sessions s
      where s.id = session_documents.session_id and s.user_id = (select auth.uid())
    )
  );

create policy "sd_delete_own" on public.session_documents for delete to authenticated
  using (
    exists (
      select 1 from public.sessions s
      where s.id = session_documents.session_id and s.user_id = (select auth.uid())
    )
  );

create or replace function public.match_session_documents(
  query_embedding vector(1536),
  query_session_id uuid,
  match_threshold double precision default 0.65,
  match_count integer default 10
)
returns table (
  id bigint,
  content text,
  metadata jsonb,
  similarity double precision
)
language sql
stable
as $$
  select
    d.id,
    d.content,
    d.metadata,
    1 - (d.embedding <=> query_embedding) as similarity
  from public.session_documents sd
  join public.documents d on d.id = sd.document_id
  where sd.session_id = query_session_id
    and (1 - (d.embedding <=> query_embedding)) >= match_threshold
  order by d.embedding <=> query_embedding
  limit match_count;
$$;

grant execute on function public.match_session_documents(vector, uuid, double precision, integer) to authenticated;
