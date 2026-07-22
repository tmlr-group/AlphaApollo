# Learning migration target

Owner: Learning group. The initial `adapters/DataProtoAdapter` restores Common's
safe inference-capture manifests into the installed verl `DataProto` class.
Learning may extend or replace that adapter while porting rollout, reward,
advantage, and trainer code here. Learning adapters may depend on Common;
Common must not depend on Learning.
