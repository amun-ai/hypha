"""artifact-manager create() must authorize the workspace it writes to (V17).

create() only checked read_write when NEITHER a workspace nor a parent was given.
Naming a workspace skipped the check entirely, and overwrite=True replaced an
existing artifact (granting the caller "*") without any right on it.
"""

import uuid

import pytest
from hypha_rpc import connect_to_server
from hypha_rpc.rpc import RemoteException

from . import SERVER_URL_SQLITE

pytestmark = pytest.mark.asyncio


async def _connect(name, token=None):
    config = {"name": name, "server_url": SERVER_URL_SQLITE}
    if token:
        config["token"] = token
    api = await connect_to_server(config)
    return api, await api.get_service("public/artifact-manager")


async def _assert_untouched(manager, artifact):
    current = await manager.read(artifact["id"])
    assert current["manifest"]["name"] == "original"
    assert current["config"]["permissions"] == artifact["config"]["permissions"]
    assert current["parent_id"] == artifact["parent_id"]
    assert current["_id"] == artifact["_id"]


@pytest.mark.parametrize("stage", [False, True])
@pytest.mark.parametrize("anonymous", [True, False])
@pytest.mark.parametrize("addressing", ["workspace", "alias", "artifact_id"])
async def test_create_in_foreign_workspace_is_denied(
    minio_server,
    fastapi_server_sqlite,
    test_user_token,
    test_user_token_2,
    addressing,
    anonymous,
    stage,
):
    owner_api, owner = await _connect("owner", test_user_token)
    other_api, other = await _connect(
        "other", None if anonymous else test_user_token_2
    )
    ws = owner_api.config["workspace"]
    assert other_api.config["workspace"] != ws

    alias = f"intruder-{uuid.uuid4().hex[:8]}"
    target = {
        "workspace": {"workspace": ws, "alias": alias},
        "alias": {"alias": f"{ws}/{alias}"},
        "artifact_id": {"artifact_id": f"{ws}/{alias}"},
    }[addressing]

    with pytest.raises(RemoteException, match="does not have permission"):
        await other.create(manifest={"name": "intruder"}, stage=stage, **target)

    with pytest.raises(RemoteException, match="does not exist"):
        await owner.read(f"{ws}/{alias}")

    await owner_api.disconnect()
    await other_api.disconnect()


async def test_overwrite_in_foreign_workspace_is_denied(
    minio_server, fastapi_server_sqlite, test_user_token, test_user_token_2
):
    owner_api, owner = await _connect("owner", test_user_token)
    other_api, other = await _connect("other", test_user_token_2)
    ws = owner_api.config["workspace"]
    # World-readable, like a published model.
    victim = await owner.create(
        alias=f"victim-{uuid.uuid4().hex[:8]}",
        manifest={"name": "original"},
        config={"permissions": {"*": "r"}},
    )

    with pytest.raises(RemoteException, match="does not have permission"):
        await other.create(
            workspace=ws,
            alias=victim["alias"],
            manifest={"name": "hijacked"},
            overwrite=True,
        )
    await _assert_untouched(owner, victim)

    await owner.delete(victim["id"])
    await owner_api.disconnect()
    await other_api.disconnect()


@pytest.mark.parametrize("stage", [False, True])
async def test_attach_right_does_not_allow_overwriting_siblings(
    minio_server, fastapi_server_sqlite, test_user_token, test_user_token_2, stage
):
    """The right to ADD children to a collection is not the right to REPLACE them."""
    owner_api, owner = await _connect("owner", test_user_token)
    other_api, other = await _connect("other", test_user_token_2)
    collection = await owner.create(
        type="collection",
        alias=f"col-{uuid.uuid4().hex[:8]}",
        manifest={"name": "collection"},
        config={"permissions": {"*": "r", "@": "rd+"}},
    )
    collection_open = await owner.create(
        type="collection",
        alias=f"col-{uuid.uuid4().hex[:8]}",
        manifest={"name": "collection"},
        config={"permissions": {"*": "r", "@": "lf+"}},
    )
    for parent in (collection, collection_open):
        victim = await owner.create(
            parent_id=parent["id"],
            alias=f"victim-{uuid.uuid4().hex[:8]}",
            manifest={"name": "original"},
        )
        with pytest.raises(RemoteException, match="does not have permission"):
            await other.create(
                parent_id=parent["id"],
                alias=victim["alias"],
                manifest={"name": "hijacked"},
                overwrite=True,
                stage=stage,
            )
        await _assert_untouched(owner, victim)

    await owner.delete(collection["id"], recursive=True)
    await owner.delete(collection_open["id"], recursive=True)
    await owner_api.disconnect()
    await other_api.disconnect()


async def test_legitimate_create_and_overwrite_still_work(
    minio_server, fastapi_server_sqlite, test_user_token, test_user_token_2
):
    owner_api, owner = await _connect("owner", test_user_token)
    other_api, other = await _connect("other", test_user_token_2)
    ws = owner_api.config["workspace"]

    # Owner names their own workspace explicitly, then overwrites.
    alias = f"mine-{uuid.uuid4().hex[:8]}"
    first = await owner.create(workspace=ws, alias=alias, manifest={"name": "one"})
    second = await owner.create(
        workspace=ws, alias=alias, manifest={"name": "two"}, overwrite=True
    )
    assert second["_id"] == first["_id"]
    assert (await owner.read(first["id"]))["manifest"]["name"] == "two"

    # A contributor adds a child to a shared collection and overwrites THEIR OWN.
    collection = await owner.create(
        type="collection",
        alias=f"col-{uuid.uuid4().hex[:8]}",
        manifest={"name": "collection"},
        config={"permissions": {"*": "r", "@": "rd+"}},
    )
    child_alias = f"child-{uuid.uuid4().hex[:8]}"
    for name in ("one", "two"):
        child = await other.create(
            parent_id=collection["id"],
            workspace=ws,
            alias=child_alias,
            manifest={"name": name},
            stage=True,
            overwrite=name == "two",
        )
        assert child["workspace"] == ws

    await owner.delete(collection["id"], recursive=True)
    await owner.delete(first["id"])
    await owner_api.disconnect()
    await other_api.disconnect()
