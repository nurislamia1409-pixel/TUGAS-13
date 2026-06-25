import numpy as np
import gymnasium as gym
import random
import matplotlib.pyplot as plt

def train_taxi(episodes, max_steps=100):
    """
    Fungsi untuk melatih agen taksi menggunakan algoritma Q-Learning.
    """
    env = gym.make("Taxi-v4")
    state_size = env.observation_space.n
    action_size = env.action_space.n
    q_table = np.zeros((state_size, action_size))

    # Parameter Q-Learning
    alpha = 0.1       # learning rate
    gamma = 0.99      # discount factor
    epsilon = 1.0     # exploration rate
    epsilon_decay = 0.995
    min_epsilon = 0.01

    rewards_all_episodes = []
    avg_rewards_per_100 = []

    for episode in range(episodes):
        state, info = env.reset()
        total_reward = 0
        
        for step in range(max_steps):
            # Exploration vs Exploitation
            if random.uniform(0, 1) < epsilon:
                action = env.action_space.sample()
            else:
                action = np.argmax(q_table[state])

            next_state, reward, terminated, truncated, info = env.step(action)

            # Update Q-Table
            q_table[state, action] = q_table[state, action] + alpha * (
                reward + gamma * np.max(q_table[next_state]) - q_table[state, action]
            )

            state = next_state
            total_reward += reward

            if terminated or truncated:
                break

        # Decay epsilon
        epsilon = max(min_epsilon, epsilon * epsilon_decay)
        rewards_all_episodes.append(total_reward)

        # Menghitung dan menyimpan rata-rata reward setiap 100 episode
        if (episode + 1) % 100 == 0:
            avg_reward = np.mean(rewards_all_episodes[-100:])
            avg_rewards_per_100.append(avg_reward)
            
    env.close()
    return q_table, rewards_all_episodes, avg_rewards_per_100

def main():
    print("="*50)
    print("Memulai Proses Training Q-Learning pada Taxi-v4")
    print("="*50)
    
    # 1. Melakukan Training Skenario
    print("\n[1/3] Training 1000 episode...")
    q_table_1000, rewards_1000, avg_1000 = train_taxi(1000)

    print("[2/3] Training 2000 episode...")
    q_table_2000, rewards_2000, avg_2000 = train_taxi(2000)

    print("[3/3] Training 5000 episode...")
    q_table_5000, rewards_5000, avg_5000 = train_taxi(5000)

    # 2. Menampilkan Hasil Evaluasi
    print("\n" + "="*50)
    print("Hasil Rata-rata Reward (100 Episode Terakhir):")
    print(f"-> 1000 Episode : {avg_1000[-1]:.2f}")
    print(f"-> 2000 Episode : {avg_2000[-1]:.2f}")
    print(f"-> 5000 Episode : {avg_5000[-1]:.2f}")
    print("="*50)

    # 3. Memunculkan Grafik (Program akan pause/berhenti di sini sampai grafik ditutup)
    print("\nMenampilkan grafik perbandingan. Silakan tutup jendela grafik untuk melanjutkan ke proses testing...")
    plt.figure(figsize=(10, 6))
    plt.plot(range(100, 1001, 100), avg_1000, label="1000 Episode", marker='o')
    plt.plot(range(100, 2001, 100), avg_2000, label="2000 Episode", marker='s')
    plt.plot(range(100, 5001, 100), avg_5000, label="5000 Episode", marker='^')
    plt.title("Perbandingan Rata-Rata Reward (Setiap 100 Episode) pada Taxi-v4")
    plt.xlabel("Episode")
    plt.ylabel("Rata-Rata Reward")
    plt.legend()
    plt.grid(True)
    plt.show() # INGAT: Jendela UI matplotlib harus di-close (X) agar script bisa lanjut ke baris berikutnya

    # 4. Melakukan Testing dengan Agent Terbaik (5000 Episode)
    print("\nMemulai Testing Agent Terbaik (Pop-up window environment Taxi akan muncul)...")
    env = gym.make("Taxi-v4", render_mode="human")
    state, info = env.reset()

    done = False
    total_reward = 0
    langkah = 0

    while not done:
        # Agent murni melakukan eksploitasi
        action = np.argmax(q_table_5000[state])
        state, reward, terminated, truncated, info = env.step(action)
        total_reward += reward
        langkah += 1
        done = terminated or truncated

    print("\n" + "="*50)
    print("TESTING SELESAI")
    print(f"Total Langkah : {langkah}")
    print(f"Total Reward  : {total_reward}")
    print("="*50)
    
    env.close()

if __name__ == "__main__":
    main()