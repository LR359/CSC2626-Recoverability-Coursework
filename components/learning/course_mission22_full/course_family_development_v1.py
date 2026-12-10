"""A complete family view of an already complete DEVELOPMENT release."""
import copy

from .course_development_reference_reader_v1 import DevelopmentReferences


class FamilyDevelopmentReferences(DevelopmentReferences):
    def __init__(self,family,snapshot='full01'):
        assert family in ['motorway','pedestrian']
        super().__init__(snapshot)
        assert self.complete and not self.linked['omitted'] and not self.linked['one_to_many_groups']
        profiles=self.table['profiles']
        selected=[i for i,p in enumerate(profiles) if p['family']==family]
        indices={old:new for new,old in enumerate(selected)}
        links=[]
        for link in self.linked['links']:
            if link['family'] != family:continue
            item=copy.deepcopy(link)
            for key in ['initial_profile_index','successor_profile_index']:item[key]=indices[item[key]]
            links.append(item)
        self.table=copy.deepcopy(self.table);self.linked=copy.deepcopy(self.linked)
        self.table['profiles']=[profiles[i] for i in selected];self.linked['links']=links
        assert len(selected)==80 and len(links)==64
        assert len({p['base_group'] for p in self.table['profiles']})==8
        self.family=family
