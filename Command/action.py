from dataclasses import dataclass, field

class Action:
    """A move, or a part of it, that can be undone and repeated"""
    def redo(self):
        self.execute()

    def __repr__(self) -> str:
        return self.__class__.__name__

@dataclass(repr=False)
class CompositeAction(Action):
    """A move made of smaller actions: everything that goes through run() is undone and repeated automatically"""
    actions: list[Action] = field(default_factory=list, init=False)

    def run(self, *actions):
        for action in actions:
            action.execute()
            self.actions.append(action)

    def undo(self):
        for action in reversed(self.actions):
            action.undo()

    def redo(self):
        for action in self.actions:
            action.redo()

    def __repr__(self) -> str:
        return "\n\t".join([self.__class__.__name__, *map(repr, self.actions)])
