from .material_workflow import (
    create_relations,
    list_relations,
    overview_relation,
    relation_fingerprint,
)

add_relations = create_relations
submit_relations = create_relations
create_material_relations = create_relations
add_material_relation = create_relations
create_relation = create_relations
submit_relation = create_relations

__all__ = [
    "create_relations", "add_relations", "submit_relations",
    "create_material_relations", "add_material_relation", "create_relation",
    "submit_relation", "list_relations", "overview_relation", "relation_fingerprint",
]
