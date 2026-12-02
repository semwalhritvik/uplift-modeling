with agg as (
    select
        treatment,
        treatment_group,
        count(*)        as user_count,
        sum(conversion) as conversions,
        sum(visit)      as visits
    from {{ ref('stg_criteo') }}
    group by treatment, treatment_group
),

rates as (
    select
        *,
        conversions / user_count as conversion_rate,
        visits / user_count      as visit_rate
    from agg
),

control as (
    select conversion_rate as ctrl_conversion_rate, visit_rate as ctrl_visit_rate
    from rates
    where treatment = 0
)

select
    r.treatment,
    r.treatment_group,
    r.user_count,
    r.conversions,
    r.visits,
    r.conversion_rate,
    r.visit_rate,
    case when r.treatment = 0 then 0 else r.conversion_rate - c.ctrl_conversion_rate end as abs_conversion_lift,
    case when r.treatment = 0 then 0 else (r.conversion_rate - c.ctrl_conversion_rate) / nullif(c.ctrl_conversion_rate, 0) end as rel_conversion_lift,
    case when r.treatment = 0 then 0 else r.visit_rate - c.ctrl_visit_rate end as abs_visit_lift,
    case when r.treatment = 0 then 0 else (r.visit_rate - c.ctrl_visit_rate) / nullif(c.ctrl_visit_rate, 0) end as rel_visit_lift
from rates r
cross join control c
order by r.treatment
