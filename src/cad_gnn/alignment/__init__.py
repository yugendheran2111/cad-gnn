"""Ground-truth face label alignment (Stage 06).

Maps every canonical OCP face (``face_id``, Stage 03 ``TopExp.MapShapes`` order) to the
original Fusion 360 face index (``fusion_face_id``) used by the annotation files, and from
there to its operation class::

    ocp_face_id -> fusion_face_id -> operation_class_id

The mapping is proposed by the STEP face colour code and verified independently against
the reference mesh (``meshes/<id>.obj`` + ``.fidx``). A part is only labelled when the
mapping is a bijection that geometry supports uniquely; everything else is quarantined
with explicit reasons.
"""
