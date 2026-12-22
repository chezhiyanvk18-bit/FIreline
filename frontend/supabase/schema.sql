create table if not exists public.profiles (
  id uuid primary key references auth.users(id) on delete cascade,
  full_name text not null default '',
  email text not null default '',
  role text not null default 'officer' check (role in ('admin', 'officer')),
  assigned_location text,
  created_at timestamptz not null default now()
);

create table if not exists public.local_update_access (
  location text primary key check (length(btrim(location)) between 1 and 120),
  enabled boolean not null default false,
  enabled_by uuid references public.profiles(id),
  enabled_at timestamptz,
  disabled_at timestamptz
);

create table if not exists public.field_reports (
  id uuid primary key default gen_random_uuid(),
  officer_id uuid not null references public.profiles(id),
  officer_name text not null default '',
  location text not null references public.local_update_access(location),
  update_type text not null check (update_type in ('Fire activity', 'Smoke sighting', 'Access or hazard', 'Resource request', 'Patrol observation', 'Other')),
  status text not null check (status in ('Active fire', 'Smoke observed', 'Contained', 'No active fire', 'Needs assessment')),
  priority text not null check (priority in ('Routine', 'Priority', 'Urgent')),
  details text not null check (length(btrim(details)) between 1 and 4000),
  created_at timestamptz not null default now()
);

create index if not exists field_reports_created_at_idx on public.field_reports(created_at desc);
create index if not exists field_reports_officer_id_idx on public.field_reports(officer_id);

create or replace function public.is_fireline_admin()
returns boolean
language sql
stable
security definer
set search_path = ''
as $$
  select exists (
    select 1 from public.profiles
    where id = auth.uid() and role = 'admin'
  );
$$;

create or replace function public.can_submit_field_report(report_location text)
returns boolean
language sql
stable
security definer
set search_path = ''
as $$
  select exists (
    select 1
    from public.profiles p
    join public.local_update_access a on a.location = report_location
    where p.id = auth.uid()
      and p.role = 'officer'
      and p.assigned_location = report_location
      and a.enabled
  );
$$;

create or replace function public.create_fireline_profile()
returns trigger
language plpgsql
security definer
set search_path = ''
as $$
begin
  insert into public.profiles (id, full_name, email)
  values (new.id, coalesce(new.raw_user_meta_data ->> 'full_name', ''), coalesce(new.email, ''))
  on conflict (id) do nothing;
  return new;
end;
$$;

drop trigger if exists on_auth_user_created_fireline on auth.users;
create trigger on_auth_user_created_fireline
  after insert on auth.users
  for each row execute procedure public.create_fireline_profile();

create or replace function public.set_field_report_identity()
returns trigger
language plpgsql
security definer
set search_path = ''
as $$
begin
  select coalesce(full_name, 'Forest officer')
    into new.officer_name
    from public.profiles
    where id = new.officer_id;
  new.created_at := now();
  return new;
end;
$$;

drop trigger if exists set_field_report_identity_before_insert on public.field_reports;
create trigger set_field_report_identity_before_insert
  before insert on public.field_reports
  for each row execute procedure public.set_field_report_identity();

alter table public.profiles enable row level security;
alter table public.local_update_access enable row level security;
alter table public.field_reports enable row level security;

drop policy if exists "Profiles visible to owner and admins" on public.profiles;
create policy "Profiles visible to owner and admins"
  on public.profiles for select to authenticated
  using (id = auth.uid() or public.is_fireline_admin());

drop policy if exists "Admins update profiles" on public.profiles;
create policy "Admins update profiles"
  on public.profiles for update to authenticated
  using (public.is_fireline_admin())
  with check (public.is_fireline_admin());

drop policy if exists "Assigned officers and admins read access" on public.local_update_access;
create policy "Assigned officers and admins read access"
  on public.local_update_access for select to authenticated
  using (
    public.is_fireline_admin()
    or exists (
      select 1 from public.profiles p
      where p.id = auth.uid()
        and p.role = 'officer'
        and p.assigned_location = local_update_access.location
    )
  );

drop policy if exists "Admins create location access" on public.local_update_access;
create policy "Admins create location access"
  on public.local_update_access for insert to authenticated
  with check (public.is_fireline_admin());

drop policy if exists "Admins change location access" on public.local_update_access;
create policy "Admins change location access"
  on public.local_update_access for update to authenticated
  using (public.is_fireline_admin())
  with check (public.is_fireline_admin());

drop policy if exists "Officers and admins read field reports" on public.field_reports;
create policy "Officers and admins read field reports"
  on public.field_reports for select to authenticated
  using (public.is_fireline_admin() or officer_id = auth.uid());

drop policy if exists "Assigned officers submit field reports" on public.field_reports;
create policy "Assigned officers submit field reports"
  on public.field_reports for insert to authenticated
  with check (
    officer_id = auth.uid()
    and public.can_submit_field_report(location)
  );

grant select, update on public.profiles to authenticated;
grant select, insert, update on public.local_update_access to authenticated;
grant select, insert on public.field_reports to authenticated;
revoke all on public.profiles, public.local_update_access, public.field_reports from anon;
revoke all on function public.is_fireline_admin() from public, anon;
revoke all on function public.can_submit_field_report(text) from public, anon;
revoke all on function public.create_fireline_profile() from public, anon, authenticated;
revoke all on function public.set_field_report_identity() from public, anon, authenticated;
grant execute on function public.is_fireline_admin() to authenticated;
grant execute on function public.can_submit_field_report(text) to authenticated;

do $$
begin
  if exists (select 1 from pg_publication where pubname = 'supabase_realtime') then
    if not exists (
      select 1 from pg_publication_tables
      where pubname = 'supabase_realtime'
        and schemaname = 'public'
        and tablename = 'local_update_access'
    ) then
      alter publication supabase_realtime add table public.local_update_access;
    end if;
    if not exists (
      select 1 from pg_publication_tables
      where pubname = 'supabase_realtime'
        and schemaname = 'public'
        and tablename = 'profiles'
    ) then
      alter publication supabase_realtime add table public.profiles;
    end if;
    if not exists (
      select 1 from pg_publication_tables
      where pubname = 'supabase_realtime'
        and schemaname = 'public'
        and tablename = 'field_reports'
    ) then
      alter publication supabase_realtime add table public.field_reports;
    end if;
  end if;
end;
$$;
