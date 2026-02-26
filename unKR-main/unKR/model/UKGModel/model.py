import torch.nn as nn
import torch


class Model(nn.Module):
    def __init__(self, args):
        super(Model, self).__init__()
        self.args = args
        self._support_entity_emb = None
        self._support_entity_emb_version = None

    def init_emb(self):
        raise NotImplementedError

    def score_func(self, head_emb, relation_emb, tail_emb):
        raise NotImplementedError

    def forward(self, triples, negs, mode):
        raise NotImplementedError

    def _get_support_entity_emb(self):
        support_triple_map = getattr(self.args, "support_triple_map", None)
        support_entity_map = getattr(self.args, "support_entity_map", None)
        if not support_triple_map and not support_entity_map:
            return None
        base_emb = self.ent_emb.weight
        rel_emb = self.rel_emb.weight
        version = base_emb._version
        cached = self._support_entity_emb
        if cached is None or self._support_entity_emb_version != version or cached.device != base_emb.device:
            support_emb = base_emb.clone()
            if support_triple_map:
                for new_id, triples in support_triple_map.items():
                    if not triples:
                        continue
                    derived = []
                    for other_id, rel_id, is_head in triples:
                        other_vec = base_emb[other_id]
                        rel_vec = rel_emb[rel_id]
                        if is_head:
                            derived.append(other_vec - rel_vec)
                        else:
                            derived.append(other_vec + rel_vec)
                    if derived:
                        support_emb[new_id] = torch.stack(derived, dim=0).mean(dim=0)
            elif support_entity_map:
                for new_id, old_ids in support_entity_map.items():
                    if not old_ids:
                        continue
                    old_ids_tensor = torch.as_tensor(old_ids, device=base_emb.device, dtype=torch.long)
                    support_emb[new_id] = base_emb.index_select(0, old_ids_tensor).mean(dim=0)
            self._support_entity_emb = support_emb
            self._support_entity_emb_version = version
        return self._support_entity_emb

    def tri2emb(self, triples, negs=None, mode="single"):
        """Get embedding of triples.

        This function get the embeddings of head, relation, and tail
        respectively. each embedding has three dimensions.

        Args:
            triples (tensor): This tensor save triples id, which dimension is
                [triples number, 3].
            negs (tensor, optional): This tenosr store the id of the entity to
                be replaced, which has one dimension. when negs is None, it is
                in the test/eval phase. Defaults to None.
            mode (str, optional): This arg indicates that the negative entity
                will replace the head or tail entity. when it is 'single', it
                means that entity will not be replaced. Defaults to 'single'.

        Returns:
            head_emb: Head entity embedding.
            relation_emb: Relation embedding.
            tail_emb: Tail entity embedding.
        """

        # if mode == "single":
        #     if negs is None:
        #         head_emb = self.ent_emb(triples[:, 0]).unsqueeze(1)  # [bs, 1, dim]
        #         relation_emb = self.rel_emb(triples[:, 1]).unsqueeze(1)  # [bs, 1, dim]
        #         tail_emb = self.ent_emb(triples[:, 2]).unsqueeze(1)  # [bs, 1, dim]
        #     else:
        #         head_emb = self.ent_emb(negs[:, 0]).unsqueeze(1)  # [bs, 1, dim]
        #         relation_emb = self.rel_emb(negs[:, 1]).unsqueeze(1)  # [bs, 1, dim]
        #         tail_emb = self.ent_emb(negs[:, 2]).unsqueeze(1)  # [bs, 1, dim]

        support_emb = None
        if negs is None:
            support_emb = self._get_support_entity_emb()

        if mode == "single":
            if support_emb is None:
                head_emb = self.ent_emb(triples[:, 0]).unsqueeze(1)  # [bs, 1, dim]
                tail_emb = self.ent_emb(triples[:, 2]).unsqueeze(1)  # [bs, 1, dim]
            else:
                head_emb = support_emb.index_select(0, triples[:, 0]).unsqueeze(1)
                tail_emb = support_emb.index_select(0, triples[:, 2]).unsqueeze(1)
            relation_emb = self.rel_emb(triples[:, 1]).unsqueeze(1)  # [bs, 1, dim]

        elif mode == "head-batch" or mode == "head_predict":
            if negs is None:
                if support_emb is None:
                    head_emb = self.ent_emb.weight.data.unsqueeze(0)  # [1, num_ent, dim]
                else:
                    head_emb = support_emb.unsqueeze(0)
            else:
                head_emb = self.ent_emb(negs)  # [bs, num_neg, dim]

            relation_emb = self.rel_emb(triples[:, 1]).unsqueeze(1)  # [bs, 1, dim]
            if support_emb is None:
                tail_emb = self.ent_emb(triples[:, 2]).unsqueeze(1)  # [bs, 1, dim]
            else:
                tail_emb = support_emb.index_select(0, triples[:, 2]).unsqueeze(1)

        elif mode == "tail-batch" or mode == "tail_predict":
            if support_emb is None:
                head_emb = self.ent_emb(triples[:, 0]).unsqueeze(1)  # [bs, 1, dim]
            else:
                head_emb = support_emb.index_select(0, triples[:, 0]).unsqueeze(1)
            relation_emb = self.rel_emb(triples[:, 1]).unsqueeze(1)  # [bs, 1, dim]

            if negs is None:
                if support_emb is None:
                    tail_emb = self.ent_emb.weight.data.unsqueeze(0)  # [1, num_ent, dim]
                else:
                    tail_emb = support_emb.unsqueeze(0)
            else:
                tail_emb = self.ent_emb(negs)  # [bs, num_neg, dim]
        return head_emb, relation_emb, tail_emb
