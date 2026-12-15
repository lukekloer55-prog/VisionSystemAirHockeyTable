"""Install this simulation update in the current directory. Standard library only."""
import hashlib
import os
from pathlib import Path
import shutil
import sys
import tempfile
from zipfile import ZipFile

# Replaced with a file allowlist and exact normalized hashes when packaging.
BASE = {'AUTOMATIC_PROGRESSION.md': 'b2e5da1c9259d2158c5dce545148a876bf8c7a39b5ac44a46e841e1cffa8f032', 'airhockey_env.py': 'e11a09e37f8e03b513b404e5f7af542a466f2686ed4a1dc93a8259dcca0f733b', 'command_guard.py': 'fc89def3a163f177f297f7341a037591042a7420868b4a8cb5f1b653b192514b', 'hybrid_movement.py': 'c95a609e3711ec553487e9cf93134b00ed35ad5aaea8234196e2e5d8925fecdd', 'mjx_movement.py': '7463223c291727687b320623a6ca3df9f9e90083c42629967c2048eda9e3095a', 'model_source.py': 'ced159f90dc7037dd0113546cf0380777c86faacc97c13b9aecf0434c5667763', 'movement_demonstrations.py': '700ee0bc8f2d98d228b5d4af91ebea4158dc9b86906f9e97e2a20976e5f625e7', 'paddle_trajectory.py': '438b729f47cc118a6343e8f6b034550a725a669d2bd916b9abea488ae893c03d', 'parallel_training.py': '190f9a92fb1f0b1607b7194a5c49cc54b3a5a09ed1ad8c66f0d5411b6ab5b67d', 'play_sequence.py': 'be007833712cb3a8a71015edf3085518d9279813726646d46e889cc05430e261', 'plotclock_demo.py': '6ec0038535b91feddc9e8b993b774ec67aa57f99cac8aff65c98ea92a3c02f22', 'plotclock_geometry.json': 'a5341db081432f640466df2c6ec023ff00fd414c6b03dd1e21dd8faf54f53dbc', 'policy_compat.py': '86f02bcb7caa0b655db94247c31a7b46f0df068d10584a7aa6260fc09e093b35', 'progression.py': 'c58255ddf7a9490fb449aae7012fecb4efbdb49b0c7cfb6464722579f018c360', 'progression_panel.html': '360c1de5f476bef94bc33863aeb145c3295a7c195efe08e596478cdcf922767b', 'puck_avoidance.py': '7167b51a5115ea95c208ce747d46a59264ea869d9dcf8e67a88146a2bd1cab93', 'servo_profile.py': '2879e37c859c7d534d369e9fed1dcf0cb018b8dae0af4f46f91b8420bf1078ed', 'skill_demonstrations.py': '24b62ae8923ae33b975a8513313bac1da21800c5c12c515487e641a375af1af7', 'skill_teacher.py': '60f99dc3b06bdcab909f32fdc77fabf9bc7160828b3b2c9ca5acc4fbb0b05ec9', 'skills_env.py': '5df00a092eaa8b4f67dde93d2ff6be03366b2a7fe3cf9bf1297792b5e72b9c1d', 'table_demo.py': '3a6547ba87264d51c6902db5bca92831096472f121879cc568c26c24fccb79b1', 'tactics.py': 'f42e75790ec931f8be9ea5b960b04add04e4d2d9c69b19661d5d363ed30ec934', 'teach_bootstrap.py': 'c7b761e5a597a5f16cc7b4efd886abb04aa04e72271520493b44108c6392c924', 'train_gpu_league.py': '85002a7fd1e76b46f69364d57cadbf197f94cf0291fd4d807422df521b399f38', 'train_progression.py': 'f53f1f0e760d00660df7cae17a64092ae2cf8807afdee12b20a4a651e47b269e', 'train_skills.py': '85c5b71d607b56318df2cdd0499456cb93cbeeda72660842c5d7b7527ea61011', 'training_analysis.py': '742de8d472084d58cf7e40df44fa99a3f492ff9f8d38c86e1b0b267eba9451d5', 'transfer_profile.py': 'bcbe239be752fe1b78ea997e562a8ad8cfbf3aa269c85e29bb1d9c2c8ac9ec76'}
FINAL = {'AUTOMATIC_PROGRESSION.md': '3303417e4ebf80f1505146bec2b21ed5e6621f5d5050fc1bdf104eed3e24310e', 'PROGRESSION_UPDATE.md': '54e3fdf7a3d494b0a989d727eacf264ddcbc486b11c48518f35dd3f8287904a4', 'airhockey_env.py': 'e11a09e37f8e03b513b404e5f7af542a466f2686ed4a1dc93a8259dcca0f733b', 'check_game_progression.py': 'c0d802fa83e6193dc9d8b7b1ed345b905184c1b8d6fb37a53c6abe5dda078f07', 'check_progression_panel.cjs': '4769a4791c93234007126e62f756e3dd1d8e12adbbe2ad46ee2b8b4b8f987ed4', 'check_progression_resume.py': 'c33bfb6e179b57685261e0c69267770abaf7b371f9861ea59ac541f27d4e1050', 'command_guard.py': 'fc89def3a163f177f297f7341a037591042a7420868b4a8cb5f1b653b192514b', 'hybrid_movement.py': 'c95a609e3711ec553487e9cf93134b00ed35ad5aaea8234196e2e5d8925fecdd', 'mjx_movement.py': '7463223c291727687b320623a6ca3df9f9e90083c42629967c2048eda9e3095a', 'model_source.py': 'ced159f90dc7037dd0113546cf0380777c86faacc97c13b9aecf0434c5667763', 'movement_demonstrations.py': '700ee0bc8f2d98d228b5d4af91ebea4158dc9b86906f9e97e2a20976e5f625e7', 'paddle_trajectory.py': '438b729f47cc118a6343e8f6b034550a725a669d2bd916b9abea488ae893c03d', 'parallel_training.py': '190f9a92fb1f0b1607b7194a5c49cc54b3a5a09ed1ad8c66f0d5411b6ab5b67d', 'play_sequence.py': 'be007833712cb3a8a71015edf3085518d9279813726646d46e889cc05430e261', 'plotclock_demo.py': '6ec0038535b91feddc9e8b993b774ec67aa57f99cac8aff65c98ea92a3c02f22', 'plotclock_geometry.json': 'a5341db081432f640466df2c6ec023ff00fd414c6b03dd1e21dd8faf54f53dbc', 'policy_compat.py': '86f02bcb7caa0b655db94247c31a7b46f0df068d10584a7aa6260fc09e093b35', 'progression.py': '4dcd0cadf7c763235241df1ad6778af1245d8f1805e91698eca155b92acaeac6', 'progression_panel.html': '6979eec34de613fdf79ce12b91c51565b17e0f557a4ac0623e456f886aa018a4', 'puck_avoidance.py': '7167b51a5115ea95c208ce747d46a59264ea869d9dcf8e67a88146a2bd1cab93', 'servo_profile.py': '2879e37c859c7d534d369e9fed1dcf0cb018b8dae0af4f46f91b8420bf1078ed', 'skill_demonstrations.py': '24b62ae8923ae33b975a8513313bac1da21800c5c12c515487e641a375af1af7', 'skill_teacher.py': '60f99dc3b06bdcab909f32fdc77fabf9bc7160828b3b2c9ca5acc4fbb0b05ec9', 'skills_env.py': '5df00a092eaa8b4f67dde93d2ff6be03366b2a7fe3cf9bf1297792b5e72b9c1d', 'table_demo.py': '3a6547ba87264d51c6902db5bca92831096472f121879cc568c26c24fccb79b1', 'tactics.py': 'f42e75790ec931f8be9ea5b960b04add04e4d2d9c69b19661d5d363ed30ec934', 'teach_bootstrap.py': 'c7b761e5a597a5f16cc7b4efd886abb04aa04e72271520493b44108c6392c924', 'train_gpu_league.py': '85002a7fd1e76b46f69364d57cadbf197f94cf0291fd4d807422df521b399f38', 'train_progression.py': 'c33bc4bef0efb90da54ed00321cb4c40047885d10165b2af590f8b3e7e2ec693', 'train_skills.py': '85c5b71d607b56318df2cdd0499456cb93cbeeda72660842c5d7b7527ea61011', 'training_analysis.py': '742de8d472084d58cf7e40df44fa99a3f492ff9f8d38c86e1b0b267eba9451d5', 'transfer_profile.py': 'bcbe239be752fe1b78ea997e562a8ad8cfbf3aa269c85e29bb1d9c2c8ac9ec76'}
FILES = ('progression.py', 'train_progression.py', 'progression_panel.html', 'AUTOMATIC_PROGRESSION.md', 'check_game_progression.py', 'check_progression_resume.py', 'check_progression_panel.cjs', 'PROGRESSION_UPDATE.md')

def digest(data):
    return hashlib.sha256(data.replace(b"\r\n", b"\n")).hexdigest()

def main():
    root = Path.cwd()
    if not (root / 'training_ui.py').is_file():
        sys.exit('Open the simulation folder containing training_ui.py and run this command again. No files changed.')
    replace = []
    for name, expected in FINAL.items():
        path = root / name
        if path.is_symlink() or (path.exists() and not path.is_file()):
            sys.exit('Unexpected file type for ' + name + '. No files changed.')
        current = digest(path.read_bytes()) if path.is_file() else None
        if current == expected:
            continue
        if current != BASE.get(name) or name not in FILES:
            sys.exit('Version mismatch in ' + name + '. This update is for the December 14 reviewed simulation. No files changed.')
        replace.append(name)
    if not replace:
        print('This progression update is already installed.')
        return
    with ZipFile(sys.argv[0]) as z:
        payload = {name: z.read(name) for name in replace}
        if any(digest(data)!=FINAL[name] for name,data in payload.items()):
            sys.exit('Archive verification failed. No files changed.')
    backup = Path(tempfile.mkdtemp(prefix='.before-progression-', dir=root))
    print('Previous source files saved in', backup)
    with tempfile.TemporaryDirectory(prefix='.install-progression-', dir=root) as stage:
        for name,data in payload.items():
            path = root/name
            if path.exists():
                shutil.copy2(path,backup/name)
                if (backup/name).read_bytes()!=path.read_bytes():
                    sys.exit('Unable to verify the backup. No source files changed.')
            (Path(stage)/name).write_bytes(data)
        installed = []
        try:
            for name in replace:
                os.replace(Path(stage)/name,root/name)
                installed.append(name)
            if any(digest((root/name).read_bytes())!=expected for name,expected in FINAL.items()):
                raise ValueError('Updated files failed verification.')
        except BaseException:
            for name in reversed(installed):
                if (backup/name).exists():
                    shutil.copy2(backup/name,root/name)
                else:
                    (root/name).unlink()
            raise
    print('Progression update installed and verified. Start the panel and resume your saved progression.')

if __name__ == '__main__':
    main()
