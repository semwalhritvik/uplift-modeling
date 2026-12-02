-- NOTE: `exposure` is deliberately NOT selected. It is a post-treatment variable
-- (it records whether the ad was actually seen, which only happens after treatment
-- assignment), so keeping it would leak treatment information into any downstream
-- feature set or outcome model. It is dropped here to prevent target/treatment leakage.
select
    cast(f0 as float)  as f0,
    cast(f1 as float)  as f1,
    cast(f2 as float)  as f2,
    cast(f3 as float)  as f3,
    cast(f4 as float)  as f4,
    cast(f5 as float)  as f5,
    cast(f6 as float)  as f6,
    cast(f7 as float)  as f7,
    cast(f8 as float)  as f8,
    cast(f9 as float)  as f9,
    cast(f10 as float) as f10,
    cast(f11 as float) as f11,
    cast(treatment as integer)  as treatment,
    cast(conversion as integer) as conversion,
    cast(visit as integer)      as visit,
    case when treatment = 1 then 'treatment' else 'control' end as treatment_group
from {{ source('raw', 'criteo_sample') }}
