-- Fails (returns a row) if the treatment share is outside the expected ~85/15 split.
select treatment_rate
from (
    select avg(treatment) as treatment_rate
    from {{ ref('stg_criteo') }}
)
where treatment_rate < 0.84 or treatment_rate > 0.86
