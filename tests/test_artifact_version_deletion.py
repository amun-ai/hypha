"""Deleting a version must not change what any other version contains.

The files of a version live in a numbered folder in the object store. The number
used to be the version's position in ``artifact.versions``, so removing an entry made
every later version read the folder of the one before it, and the next new version
was written into a folder that still held another version's files.
"""

import httpx
import pytest
import pytest_asyncio
from hypha_rpc import connect_to_server

from . import SERVER_URL_SQLITE

pytestmark = pytest.mark.asyncio


class _Artifact:
    def __init__(self, manager, artifact_id):
        self.am, self.id = manager, artifact_id

    async def put(self, files):
        async with httpx.AsyncClient() as client:
            for path, text in files.items():
                url = await self.am.put_file(self.id, file_path=path)
                response = await client.put(url, content=text.encode())
                response.raise_for_status()

    async def draft(self, version, files):
        await self.am.edit(
            self.id, manifest={"name": version}, version="new", stage=True
        )
        await self.put(files)

    async def publish(self, version, files):
        await self.draft(version, files)
        await self.am.commit(self.id, version=version)

    async def files(self, version):
        """What a version contains, read back the way a user reads it."""
        contents = {}
        async with httpx.AsyncClient() as client:
            for entry in await self.am.list_files(self.id, version=version):
                url = await self.am.get_file(
                    self.id, file_path=entry["name"], version=version
                )
                response = await client.get(url)
                response.raise_for_status()
                contents[entry["name"]] = response.text
        return contents

    async def names(self):
        return [v["version"] for v in (await self.am.read(self.id))["versions"]]


def _files(version):
    """Every version has a file of its own as well as a shared name."""
    return {"note.txt": f"note of {version}", f"only-{version}.txt": version}


@pytest_asyncio.fixture
async def artifact(minio_server, fastapi_server_sqlite, test_user_token):
    """An artifact with the published versions a, b, c and d."""
    api = await connect_to_server(
        {
            "name": "version deletion",
            "server_url": SERVER_URL_SQLITE,
            "token": test_user_token,
        }
    )
    manager = await api.get_service("public/artifact-manager")
    created = await manager.create(manifest={"name": "a"}, stage=True)
    result = _Artifact(manager, created["id"])
    await result.put(_files("a"))
    await manager.commit(result.id, version="a")
    for version in "bcd":
        await result.publish(version, _files(version))
    for version in "abcd":
        assert await result.files(version) == _files(version)
    yield result
    await manager.delete(result.id)
    await api.disconnect()


@pytest.mark.parametrize("delete_files", [False, True])
@pytest.mark.parametrize("victim", ["a", "b", "c", "d"])
async def test_the_other_versions_keep_their_files(artifact, victim, delete_files):
    await artifact.am.delete(artifact.id, version=victim, delete_files=delete_files)

    left = [version for version in "abcd" if version != victim]
    assert await artifact.names() == left
    for version in left:
        assert await artifact.files(version) == _files(version)


@pytest.mark.parametrize("victim", ["b", "d"])
async def test_each_version_keeps_its_own_manifest(artifact, victim):
    await artifact.am.delete(artifact.id, version=victim)

    left = "abcd".replace(victim, "")
    for version in left:
        read = await artifact.am.read(artifact.id, version=version)
        assert read["manifest"]["name"] == version
    assert (await artifact.am.read(artifact.id))["manifest"]["name"] == left[-1]


@pytest.mark.parametrize("victim", ["b", "d"])
async def test_a_new_version_gets_a_folder_of_its_own(artifact, victim):
    """It used to be written over the newest old version, or next to the leftovers of a
    deleted one, whose files then showed up in it."""
    await artifact.am.delete(artifact.id, version=victim)
    await artifact.publish("e", {"note.txt": "note of e"})

    assert await artifact.files("e") == {"note.txt": "note of e"}
    for version in "abcd".replace(victim, ""):
        assert await artifact.files(version) == _files(version)


async def test_discarding_a_draft_leaves_the_published_versions(artifact):
    await artifact.am.delete(artifact.id, version="b")
    await artifact.draft("e", {"note.txt": "draft"})
    await artifact.am.discard(artifact.id)

    for version in "acd":
        assert await artifact.files(version) == _files(version)


async def test_deleting_while_a_draft_is_open(artifact):
    """The draft's files stay with the draft."""
    await artifact.draft("e", {"note.txt": "note of e"})
    await artifact.am.delete(artifact.id, version="b")
    await artifact.am.commit(artifact.id, version="e")

    assert await artifact.files("e") == {"note.txt": "note of e"}
    for version in "acd":
        assert await artifact.files(version) == _files(version)


async def test_a_version_with_staged_changes_is_not_deleted(artifact):
    """The changes are written over the version's own files, with the originals kept
    aside. Without the version, a discard would restore them into another one."""
    await artifact.am.edit(artifact.id, stage=True)
    await artifact.put({"note.txt": "changed"})
    with pytest.raises(Exception, match="staged changes"):
        await artifact.am.delete(artifact.id, version="d")
    await artifact.am.delete(artifact.id, version="a")
    await artifact.am.discard(artifact.id)

    for version in "bcd":
        assert await artifact.files(version) == _files(version)


async def test_several_deletes_and_uploads_in_turn(artifact):
    await artifact.am.delete(artifact.id, version="b")
    await artifact.publish("e", _files("e"))
    await artifact.am.delete(artifact.id, version="a")
    await artifact.publish("f", _files("f"))
    await artifact.am.delete(artifact.id, version="f")
    await artifact.publish("g", _files("g"))

    assert await artifact.names() == ["c", "d", "e", "g"]
    for version in "cdeg":
        assert await artifact.files(version) == _files(version)


async def test_a_position_and_a_copy_find_the_right_files(artifact):
    await artifact.am.delete(artifact.id, version="b")
    assert await artifact.files(1) == _files("c")

    copy = await artifact.am.duplicate(artifact.id, stage=False)
    copied = _Artifact(artifact.am, copy["id"])
    try:
        assert await copied.files("latest") == _files("d")
    finally:
        await artifact.am.delete(copied.id)


async def test_an_automatic_name_is_not_given_twice(artifact):
    """The default name counted the versions, so after a delete it could repeat one."""
    await artifact.publish("v4", _files("v4"))
    await artifact.am.delete(artifact.id, version="a")
    await artifact.draft("x", {"note.txt": "automatic"})
    await artifact.am.commit(artifact.id)

    names = await artifact.names()
    assert len(set(names)) == len(names)
    assert await artifact.files("v4") == _files("v4")
    assert await artifact.files(names[-1]) == {"note.txt": "automatic"}


async def _delete_all(artifact):
    for version in "abcd":
        await artifact.am.delete(artifact.id, version=version)
    assert await artifact.names() == []


async def test_a_draft_after_all_versions_were_deleted(artifact):
    await _delete_all(artifact)
    await artifact.am.edit(artifact.id, manifest={"name": "e"}, stage=True)
    await artifact.put({"note.txt": "note of e"})
    await artifact.am.commit(artifact.id, version="e")

    assert await artifact.files("e") == {"note.txt": "note of e"}


@pytest.mark.parametrize("version", [None, "new"])
async def test_a_direct_edit_after_all_versions_were_deleted(artifact, version):
    await _delete_all(artifact)
    await artifact.am.edit(artifact.id, manifest={"name": "e"}, version=version)

    assert await artifact.files("latest") == {}


@pytest.mark.parametrize("stage", [False, True])
async def test_an_old_artifact_without_version_entries_keeps_its_files(artifact, stage):
    """It has stored files and a stored manifest, but an empty version list."""
    created = await artifact.am.create(manifest={"name": "old"}, stage=True)
    old = _Artifact(artifact.am, created["id"])
    await old.put({"note.txt": "old"})
    await old.am.discard_changes(old.id)  # drops the draft, leaves what is stored
    assert await old.names() == []

    await old.am.edit(old.id, manifest={"name": "edited"}, stage=stage)
    if stage:
        await old.am.commit(old.id)
    assert await old.files("latest") == {"note.txt": "old"}
    await old.am.delete(old.id)


async def test_what_the_artifact_shows_after_deleting_the_latest_version(artifact):
    await artifact.publish("e", {f"{i}.txt": "x" for i in range(5)})
    await artifact.am.edit(artifact.id, config={"mark": "kept"})
    await artifact.am.delete(artifact.id, version="e")

    shown = await artifact.am.read(artifact.id)
    assert shown["manifest"]["name"] == "d"
    assert shown["file_count"] == len(_files("d"))
    assert shown["config"]["mark"] == "kept"


async def test_a_git_artifact_keeps_its_current_content(artifact):
    """Its content is in the repository. Deleting a version entry must not bring an
    older manifest or another file count back."""
    config = {"storage": "git"}
    created = await artifact.am.create(
        manifest={"name": "first"}, config=config, stage=True
    )
    git = _Artifact(artifact.am, created["id"])
    await git.put({"1.txt": "1", "2.txt": "2"})
    await git.am.commit(git.id)
    await git.am.edit(git.id, manifest={"name": "second"}, version="new")
    await git.am.edit(git.id, manifest={"name": "current"}, stage=True)
    await git.put({"3.txt": "3"})
    await git.am.commit(git.id)
    before = await git.am.read(git.id)
    assert (before["manifest"]["name"], before["file_count"]) == ("current", 3)

    await git.am.delete(git.id, version="v1")
    after = await git.am.read(git.id)
    assert (after["manifest"]["name"], after["file_count"]) == ("current", 3)
    await git.am.delete(git.id)
